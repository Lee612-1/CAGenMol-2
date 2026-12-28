"""Authenticated workspaces, request guards and optional anonymous intranet mode."""
import hashlib
import hmac
import os
import re
import secrets
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import quote
from fastapi import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, RedirectResponse
from . import auth
from .config import settings

SHARED = os.environ.get('CAGEN_SHARED', '0') == '1' or auth.ENABLED
CURRENT = ContextVar('cagenmol_visitor', default='local')
COOKIE = 'cagenmol_workspace'
ROOT = settings.paths.work_root / 'owners'
ROOT.mkdir(parents=True, exist_ok=True)
secret_path = settings.paths.work_root / '.session_secret'
try:
    fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(secrets.token_hex(32))
except FileExistsError:
    pass
SECRET = secret_path.read_bytes()

def owner():
    return CURRENT.get() if SHARED else 'local'

def owns(owner_id):
    return not SHARED or (owner_id is not None and hmac.compare_digest(owner_id, owner()))

def claim(kind, ident, owner_id=None):
    dest = ROOT / kind
    dest.mkdir(parents=True, exist_ok=True)
    (dest / ident).write_text(owner_id or owner())

def allowed(kind, ident):
    if not SHARED:
        return True
    if not re.fullmatch(r'[a-f0-9]{12}(\.(pdb|cif|mmcif))?', ident):
        return False
    path = ROOT / kind / ident
    return path.is_file() and owns(path.read_text())

def require(kind, ident):
    if not allowed(kind, ident):
        raise HTTPException(404, '当前工作区没有此资源')

class WorkspaceMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        try:
            response = await self._dispatch(request, call_next)
        except HTTPException as exc:
            response=JSONResponse({'detail':exc.detail},status_code=exc.status_code,headers=exc.headers)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='same-origin'
        response.headers['Permissions-Policy']='camera=(), microphone=(), geolocation=()'
        response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; worker-src 'self' blob:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
        if request.url.scheme=='https':response.headers['Strict-Transport-Security']='max-age=31536000'
        if request.url.path.startswith('/api/'):
            response.headers['Cache-Control']='private, no-store'
        return response

    async def _dispatch(self, request, call_next):
        if auth.ENABLED:
            import asyncio
            from .request_guard import admit
            path=request.url.path
            if path.startswith('/api/'):
                ip=request.client.host if request.client else 'unknown'
                admit(('ip',ip),30,120)
            user=await asyncio.to_thread(auth.authenticate, request)
            request.state.user=user
            public={'/api/auth/login','/api/auth/register','/api/auth/guest','/api/auth/session','/api/auth/username-availability'}
            protected=re.fullmatch(r'(?P<prefix>/(?:zh|en|ja))?/(?P<page>studio|admin|account)/?',path)
            if protected and not user:
                target = path + ('?' + request.url.query if request.url.query else '')
                return RedirectResponse((protected['prefix'] or '')+'/login?next='+quote(target,safe='/?=&'), status_code=303)
            if path.startswith('/api/') and path not in public and not user:
                raise HTTPException(401,'请先登录')
            if user and path.startswith('/api/'):
                cost=4 if path.endswith(('/molecule.sdf','/molecule.svg')) else 1
                admit(('user',user['id']),6,90,cost)
            # Authenticated users must also use the bounded, owner-isolated Studio API.
            if path.rstrip('/') == '/api/generate' or path.startswith('/api/job/'):
                raise HTTPException(410,'请使用 /api/studio 任务接口')
            if request.method not in ('GET','HEAD','OPTIONS'):
                origin=request.headers.get('origin')
                expected=str(request.base_url).rstrip('/')
                if (origin and origin!=expected) or request.headers.get('sec-fetch-site')=='cross-site':
                    raise HTTPException(403,'请求来源无效')
                if path not in public and user and not hmac.compare_digest(request.headers.get('x-csrf-token',''),user['csrf']):
                    raise HTTPException(403,'会话验证失败，请刷新页面')
                length=request.headers.get('content-length')
                if not length or not length.isdigit():raise HTTPException(411,'请求需要 Content-Length')
                limit=21*1024**2 if path=='/api/upload' else 11*1024**2 if path=='/api/studio/documents' else 65536
                if len(length)>12 or int(length)>limit:raise HTTPException(413,'请求内容过大')
                if user:
                    await asyncio.to_thread(auth.rate_limit,'write:'+user['id'],30,60)
            token=CURRENT.set(user['workspace'] if user else 'anonymous')
            try:return await call_next(request)
            finally:CURRENT.reset(token)
        if not SHARED:
            return await call_next(request)
        # The old, unbounded demo API is deliberately unavailable on the shared server.
        if request.url.path == '/api/generate' or request.url.path.startswith('/api/job/'):
            return JSONResponse({'detail': '请使用 /api/studio 任务接口'}, status_code=410)
        supplied = request.cookies.get(COOKIE, '')
        sid, _, signature = supplied.partition('.')
        valid = bool(re.fullmatch('[a-f0-9]{32}', sid)) and hmac.compare_digest(
            signature, hmac.new(SECRET, sid.encode(), hashlib.sha256).hexdigest())
        if not valid:
            sid = secrets.token_hex(16)
        token = CURRENT.set(sid)
        try:
            response = await call_next(request)
            if not valid:
                signed = sid + '.' + hmac.new(SECRET, sid.encode(), hashlib.sha256).hexdigest()
                response.set_cookie(COOKIE, signed, max_age=60*60*24*90,
                                    httponly=True, samesite='lax', secure=request.url.scheme == 'https')
            if request.url.path.startswith('/api/'):
                response.headers['Cache-Control'] = 'private, no-store'
            return response
        finally:
            CURRENT.reset(token)
