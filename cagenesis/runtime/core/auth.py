"""SQLite accounts, revocable opaque sessions, invitations and atomic usage budgets."""
import hashlib
import hmac
import os
import re
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from fastapi import APIRouter, HTTPException, Request, Response, Depends, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .config import settings

ENABLED = os.environ.get('CAGEN_AUTH_ENABLED') == '1'
GUEST_ENABLED = os.environ.get('CAGEN_GUEST_LOGIN') == '1'
DB = Path(os.environ.get('CAGEN_AUTH_DB', str(settings.paths.work_root / 'accounts.sqlite3')))
COOKIE = 'cagenmol_session'
SESSION_SECONDS = 86400
_kdf_slots = threading.BoundedSemaphore(2)
def auth_available(request:Request):
    if not ENABLED and request.url.path!='/api/auth/session':raise HTTPException(404,'Authentication disabled')
router = APIRouter(prefix='/api/auth',dependencies=[Depends(auth_available)])

def digest(value):return hashlib.sha256(value.encode()).hexdigest()

@contextmanager
def database():
    db=sqlite3.connect(DB,timeout=10)
    db.row_factory=sqlite3.Row
    try:
        with db:yield db
    finally:db.close()

def initialize():
    DB.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(DB,os.O_CREAT|os.O_RDWR,0o600);os.close(fd);DB.chmod(0o600)
    with database() as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript('''
        CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, username TEXT UNIQUE COLLATE NOCASE NOT NULL,
          password TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user', enabled INTEGER NOT NULL DEFAULT 1,
          workspace TEXT UNIQUE NOT NULL, created REAL NOT NULL, llm_daily INTEGER NOT NULL DEFAULT 40, jobs_daily INTEGER NOT NULL DEFAULT 60);
        CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id TEXT NOT NULL, csrf TEXT NOT NULL, expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS invites(id TEXT PRIMARY KEY, secret TEXT UNIQUE NOT NULL, uses_left INTEGER NOT NULL, expires REAL NOT NULL, created_by TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS usage(day TEXT NOT NULL, subject TEXT NOT NULL, kind TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY(day,subject,kind));
        CREATE TABLE IF NOT EXISTS limits(key TEXT PRIMARY KEY, window INTEGER NOT NULL, count INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, time REAL NOT NULL, actor TEXT, action TEXT NOT NULL, subject TEXT);
        CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        for k,v in [('registration','invite'),('llm_enabled','1'),('llm_global_daily','200')]:
            db.execute('INSERT OR IGNORE INTO config VALUES(?,?)',(k,v))

def password_hash(password,salt=None):
    if not _kdf_slots.acquire(blocking=False):raise HTTPException(429,'认证服务繁忙，请稍后重试',headers={'Retry-After':'5'})
    try:
        salt=salt or secrets.token_hex(16)
        value=hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=2**17,r=8,p=1,maxmem=256*1024**2).hex()
        return 'scrypt17$'+salt+'$'+value
    finally:_kdf_slots.release()

def verify(password,encoded):
    _,salt,_=encoded.split('$')
    return hmac.compare_digest(password_hash(password,salt),encoded)

# A fixed, valid salt ensures unknown accounts pay the same hashing cost.
_DUMMY = 'scrypt17$'+'ab'*16+'$'+'00'*64

def rate_limit(key,limit,seconds):
    window=int(time.time())//seconds
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute('SELECT window,count FROM limits WHERE key=?',(key,)).fetchone()
        n=(row['count'] if row and row['window']==window else 0)+1
        if n>limit:raise HTTPException(429,'请求过于频繁，请稍后重试',headers={'Retry-After':str(seconds)})
        db.execute('INSERT OR REPLACE INTO limits VALUES(?,?,?)',(key,window,n))
        # Bound storage even when a client tries many different usernames.
        if key=='auth-global':db.execute('DELETE FROM limits WHERE window < ?', (int(time.time())//900-2,))

def login_limits(request,username):
    rate_limit('auth-global',40,900)
    ip=request.client.host if request.client else 'unknown'
    rate_limit('auth-ip:'+digest(ip),12,900)
    rate_limit('auth-user:'+digest(username.lower()),8,900)

def authenticate(request):
    value=request.cookies.get(COOKIE,'')
    if len(value)!=43:return None
    with database() as db:
        row=db.execute('SELECT u.*,s.csrf,s.token FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=? AND s.expires>? AND u.enabled=1',(digest(value),time.time())).fetchone()
        return dict(row) if row else None

def public_user(u):return {k:u[k] for k in ('id','username','role','llm_daily','jobs_daily')}
def audit(db,actor,action,subject=''):db.execute('INSERT INTO audit(time,actor,action,subject) VALUES(?,?,?,?)',(time.time(),actor,action,subject))
def config(db):return dict(db.execute('SELECT key,value FROM config').fetchall())
def required(request):
    u=getattr(request.state,'user',None)
    if not u:raise HTTPException(401,'请先登录')
    return u

def admin(request):
    u=required(request)
    if u['role']!='admin':raise HTTPException(403,'仅管理员可操作')
    return u

def issue_session(db,u,response,request):
    token=secrets.token_urlsafe(32);csrf=secrets.token_urlsafe(24)
    db.execute('DELETE FROM sessions WHERE expires<?',(time.time(),))
    # Limit concurrent sessions per account; oldest sessions expire first.
    db.execute('DELETE FROM sessions WHERE user_id=? AND token NOT IN (SELECT token FROM sessions WHERE user_id=? ORDER BY expires DESC LIMIT 4)',(u['id'],u['id']))
    db.execute('INSERT INTO sessions VALUES(?,?,?,?)',(digest(token),u['id'],csrf,time.time()+SESSION_SECONDS))
    response.set_cookie(COOKIE,token,max_age=SESSION_SECONDS,httponly=True,secure=request.url.scheme=='https',samesite='strict',path='/')
    response.headers['Cache-Control']='no-store'
    return dict(user=public_user(u),csrf=csrf)

class Credentials(BaseModel):
    model_config=ConfigDict(extra='forbid')
    username:str=Field(pattern=r'^[A-Za-z0-9_]{3,32}$')
    password:str=Field(min_length=8,max_length=128)
class Registration(Credentials):
    invitation:str=Field(min_length=8,max_length=128)
    @field_validator('password')
    @classmethod
    def strong_registration_password(cls,value):
        if not all(re.search(pattern,value) for pattern in (r'[A-Z]',r'[a-z]',r'[0-9]')):
            raise ValueError('密码至少 8 位，须包含大写字母、小写字母和数字。')
        return value
class PasswordChange(BaseModel):
    current_password:str=Field(min_length=1,max_length=128)
    new_password:str=Field(min_length=8,max_length=128)
class Invitation(BaseModel):
    uses:int=Field(1,ge=1,le=20)
    days:int=Field(7,ge=1,le=30)
class UserUpdate(BaseModel):
    enabled:bool
    llm_daily:int=Field(40,ge=0,le=1000)
    jobs_daily:int=Field(60,ge=0,le=1000)
class Policy(BaseModel):
    registration: str=Field(pattern=r'^(closed|invite)$')
    llm_enabled:bool
    llm_global_daily:int=Field(200,ge=0,le=10000)

@router.get('/session')
def session(request:Request):
    if not ENABLED:return dict(enabled=False,user=None,csrf='',registration='closed',guest_enabled=False)
    u=getattr(request.state,'user',None)
    with database() as db:c=config(db)
    return dict(enabled=True,user=public_user(u) if u else None,csrf=u['csrf'] if u else '',registration=c['registration'],guest_enabled=GUEST_ENABLED)

@router.post('/guest')
def guest_login(request:Request,response:Response):
    if not GUEST_ENABLED:raise HTTPException(403,'内网快捷体验未启用')
    ip=request.client.host if request.client else 'unknown'
    rate_limit('guest-global',120,900)
    rate_limit('guest-ip:'+digest(ip),20,900)
    uid=secrets.token_hex(16)
    username='guest_'+secrets.token_hex(3)
    workspace=secrets.token_hex(16)
    # Non-loginable random scrypt sentinel; guest session is authenticated via opaque cookie only.
    pw='scrypt17$'+secrets.token_hex(16)+'$'+secrets.token_hex(32)
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute("INSERT INTO users(id,username,password,role,enabled,workspace,created,llm_daily,jobs_daily) VALUES(?,?,?,'guest',1,?,?,200,150)",
            (uid,username,pw,workspace,time.time()))
        u=db.execute('SELECT * FROM users WHERE id=?',(uid,)).fetchone()
        audit(db,uid,'guest_login',username)
        return issue_session(db,u,response,request)

@router.post('/login')
def login(req:Credentials,request:Request,response:Response):
    login_limits(request,req.username)
    with database() as db:u=db.execute('SELECT * FROM users WHERE username=?',(req.username,)).fetchone()
    ok=verify(req.password,u['password'] if u else _DUMMY)
    if not u or not ok or not u['enabled']:raise HTTPException(401,'用户名或密码不正确')
    with database() as db:
        audit(db,u['id'],'login')
        return issue_session(db,u,response,request)

@router.get('/username-availability')
def username_availability(request:Request,username:str=Query(min_length=3,max_length=32,pattern=r'^[A-Za-z0-9_]{3,32}$')):
    rate_limit('username-check-global',120,60)
    ip=request.client.host if request.client else 'unknown'
    rate_limit('username-check-ip:'+digest(ip),30,60)
    with database() as db:
        db.execute('DELETE FROM limits WHERE key LIKE ? AND window < ?',('username-check-%',int(time.time())//60-2))
        open_registration=config(db)['registration']=='invite'
        taken=db.execute('SELECT 1 FROM users WHERE username=?',(username,)).fetchone()
    if not open_registration:raise HTTPException(403,'注册暂未开放')
    return dict(available=not bool(taken))

@router.post('/register')
def register(req:Registration,request:Request,response:Response):
    login_limits(request,req.username)
    with database() as db:
        c=config(db)
        invite=db.execute('SELECT * FROM invites WHERE secret=? AND uses_left>0 AND expires>?',(digest(req.invitation),time.time())).fetchone()
        if c['registration']!='invite' or not invite:raise HTTPException(403,'注册未开放或邀请码无效')
    pw=password_hash(req.password)
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        if config(db)['registration']!='invite':raise HTTPException(403,'注册未开放或邀请码无效')
        changed=db.execute('UPDATE invites SET uses_left=uses_left-1 WHERE id=? AND uses_left>0 AND expires>?',(invite['id'],time.time())).rowcount
        if not changed:raise HTTPException(403,'注册未开放或邀请码无效')
        uid=secrets.token_hex(16)
        try:db.execute('INSERT INTO users(id,username,password,workspace,created) VALUES(?,?,?,?,?)',(uid,req.username,pw,secrets.token_hex(16),time.time()))
        except sqlite3.IntegrityError:raise HTTPException(409,'用户名不可用')
        u=db.execute('SELECT * FROM users WHERE id=?',(uid,)).fetchone()
        audit(db,uid,'register',invite['id'])
        return issue_session(db,u,response,request)

@router.post('/logout')
def logout(request:Request,response:Response):
    u=required(request)
    with database() as db:db.execute('DELETE FROM sessions WHERE token=?',(u['token'],))
    response.delete_cookie(COOKIE,path='/');return {'ok':True}

@router.post('/password')
def change_password(req:PasswordChange,request:Request,response:Response):
    u=required(request);rate_limit('password:'+u['id'],5,900)
    if not verify(req.current_password,u['password']):raise HTTPException(400,'当前密码不正确')
    pw=password_hash(req.new_password)
    with database() as db:
        db.execute('UPDATE users SET password=? WHERE id=?',(pw,u['id']))
        db.execute('DELETE FROM sessions WHERE user_id=?',(u['id'],));audit(db,u['id'],'password_changed')
        return issue_session(db,u,response,request)

def consume(workspace,kind):
    if not ENABLED:return
    day=time.strftime('%Y-%m-%d',time.gmtime())
    with database() as db:
        db.execute('BEGIN IMMEDIATE')
        u=db.execute('SELECT * FROM users WHERE workspace=? AND enabled=1',(workspace,)).fetchone()
        if not u:raise ValueError('账号不可用，请重新登录')
        c=config(db)
        if kind=='llm' and c['llm_enabled']!='1':raise ValueError('管理员已暂停对话服务')
        agent_tools_limit = max(20, int(os.environ.get('CAGEN_AGENT_TOOLS_DAILY', '240')))
        pocket_limit = max(10, int(os.environ.get('CAGEN_POCKET_DAILY', '60')))
        limit = (u['llm_daily'] if kind=='llm'
                 else u['jobs_daily'] if kind=='jobs'
                 else agent_tools_limit if kind=='agent_tools'
                 else pocket_limit if kind=='pocket'
                 else 20)
        bounds=[(u['id'],limit)]
        if kind=='llm':
            global_floor = int(os.environ.get('CAGEN_LLM_GLOBAL_DAILY', '0'))
            bounds.append(('*', max(int(c['llm_global_daily']), global_floor)))
        for who,limit in bounds:
            row=db.execute('SELECT count FROM usage WHERE day=? AND subject=? AND kind=?',(day,who,kind)).fetchone()
            if row and row[0]>=limit or limit==0:raise ValueError('今日使用额度已用完，请明天再试或联系管理员')
        for who,_ in bounds:
            db.execute('INSERT INTO usage VALUES(?,?,?,1) ON CONFLICT(day,subject,kind) DO UPDATE SET count=count+1',(day,who,kind))

@router.get('/usage')
def own_usage(request:Request):
    u=required(request);day=time.strftime('%Y-%m-%d',time.gmtime())
    with database() as db:counts=dict(db.execute('SELECT kind,count FROM usage WHERE day=? AND subject=?',(day,u['id'])).fetchall())
    return dict(day=day,used=counts,limits=dict(llm=u['llm_daily'],jobs=u['jobs_daily']))

@router.get('/admin')
def dashboard(request:Request):
    admin(request)
    with database() as db:
        day=time.strftime('%Y-%m-%d',time.gmtime())
        return dict(policy=config(db),users=[dict(r) for r in db.execute('SELECT id,username,role,enabled,created,llm_daily,jobs_daily FROM users ORDER BY created')],invites=[dict(r) for r in db.execute('SELECT id,uses_left,expires FROM invites ORDER BY expires DESC LIMIT 100')],usage=[dict(r) for r in db.execute('SELECT subject,kind,count FROM usage WHERE day=?',(day,))],audit=[dict(r) for r in db.execute('SELECT a.time,u.username,a.action,a.subject FROM audit a LEFT JOIN users u ON u.id=a.actor ORDER BY a.id DESC LIMIT 50')])

@router.post('/admin/invitations')
def create_invitation(req:Invitation,request:Request):
    u=admin(request);code=secrets.token_urlsafe(24);ident=secrets.token_hex(8)
    with database() as db:
        db.execute('INSERT INTO invites VALUES(?,?,?,?,?)',(ident,digest(code),req.uses,time.time()+req.days*86400,u['id']));audit(db,u['id'],'invite_created',ident)
    return dict(id=ident,code=code)

@router.post('/admin/invitations/{ident}/revoke')
def revoke_invitation(ident:str,request:Request):
    u=admin(request)
    with database() as db:
        db.execute('UPDATE invites SET uses_left=0 WHERE id=?',(ident,));audit(db,u['id'],'invite_revoked',ident)
    return {'ok':True}

@router.post('/admin/users/{uid}')
def update_user(uid:str,req:UserUpdate,request:Request):
    u=admin(request)
    if uid==u['id'] and not req.enabled:raise HTTPException(400,'不能停用当前管理员')
    with database() as db:
        db.execute('UPDATE users SET enabled=?,llm_daily=?,jobs_daily=? WHERE id=?',(req.enabled,req.llm_daily,req.jobs_daily,uid))
        if not req.enabled:db.execute('DELETE FROM sessions WHERE user_id=?',(uid,))
        audit(db,u['id'],'user_updated',uid)
    return {'ok':True}

@router.post('/admin/policy')
def update_policy(req:Policy,request:Request):
    u=admin(request)
    with database() as db:
        for k,v in req.model_dump().items():db.execute('UPDATE config SET value=? WHERE key=?',(str(int(v)) if isinstance(v,bool) else str(v),k))
        audit(db,u['id'],'policy_updated')
    return {'ok':True}

if ENABLED:initialize()
