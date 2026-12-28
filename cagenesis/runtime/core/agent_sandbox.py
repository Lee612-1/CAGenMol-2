"""Single-process, read-only Linux sandbox. Fails closed; never falls back to host exec.

Only a copied language runtime and this invocation's input are mounted. No /proc,
/sys, /home, GPU, sockets, credentials or writable tmpfs is visible. The seccomp
allowlist excludes child creation and networking. Hard rlimits cover the entire
process lifetime, including re-exec. Parent drains bounded pipes and kills/reaps
the process group on timeout, cancellation or output overflow.
"""
import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time

SLOTS = asyncio.Semaphore(2)

def runtime():
    value = os.environ.get('CAGEN_AGENT_RUNTIME', '')
    return Path(value) if value else None

def ready():
    root = runtime()
    return bool(root and (root / 'root/runtime/bin/python').is_file()
                and (root / 'seccomp.bpf').is_file() and shutil.which('bwrap') and shutil.which('prlimit'))

async def execute(kind, *, code='', data=None, pdf=None, document=None, file_format=''):
    if not ready(): raise ValueError('隔离执行环境暂不可用，请稍后重试')
    if kind not in ('python', 'pdf', 'document'): raise ValueError('未知隔离任务')
    if len(code) > 12000: raise ValueError('代码过长')
    root = runtime()
    if SLOTS.locked(): raise ValueError('文档与代码服务繁忙，请稍后重试')
    async with SLOTS:
        with tempfile.TemporaryDirectory(prefix='cagenmol-agent-') as temporary:
            work = Path(temporary)
            if kind == 'python':
                (work / 'code.py').write_text(code)
                (work / 'data.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
                command = ['/runtime/bin/python', '-I', '-S', '-u', '/input/code.py']
                limit, seconds = 24000, 10
            elif kind == 'pdf':
                if pdf is None or len(pdf) > 10 * 1024**2: raise ValueError('PDF 最大为 10 MB')
                (work / 'document.pdf').write_bytes(pdf)
                command = ['/usr/bin/pdftotext', '-enc', 'UTF-8', '-layout', '-f', '1', '-l', '150', '/input/document.pdf', '-']
                limit, seconds = 1024 * 1024, 15
            else:
                if document is None or len(document) > 10 * 1024**2: raise ValueError('文档最大为 10 MB')
                if file_format not in ('doc', 'docx', 'txt', 'md', 'csv', 'tsv', 'json'): raise ValueError('不支持的文档格式')
                (work / 'document').write_bytes(document)
                if file_format == 'doc':
                    if not (root / 'root/usr/bin/catdoc').is_file(): raise ValueError('Word 读取环境暂不可用')
                    command = ['/usr/bin/catdoc', '-w', '-d', 'utf-8', '/input/document']
                else:
                    shutil.copyfile(Path(__file__).with_name('document_extract.py'), work / 'extract.py')
                    command = ['/runtime/bin/python', '-I', '-S', '-u', '/input/extract.py', file_format]
                limit, seconds = 1024 * 1024, 15
            args = [shutil.which('prlimit'), '--as=536870912:536870912', '--cpu=8:8',
                    '--fsize=0:0', '--nofile=64:64', '--core=0:0', shutil.which('bwrap'),
                    '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
                    '--ro-bind', str(root / 'root'), '/', '--ro-bind', str(work), '/input',
                    '--ro-bind', '/dev/null', '/dev/null', '--ro-bind', '/dev/urandom', '/dev/urandom',
                    '--chdir', '/input']
            started = time.monotonic()
            with (root / 'seccomp.bpf').open('rb') as seccomp:
                args += ['--seccomp', str(seccomp.fileno()), '--'] + command
                proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    # Guest HOME is read-only inside the sandbox; the parent environment is untouched.
                    env={'PATH': '/runtime/bin:/usr/bin', 'LANG': 'C.UTF-8', 'PYTHONDONTWRITEBYTECODE': '1', 'HOME': '/input'},
                    pass_fds=(seccomp.fileno(),), start_new_session=True)
            async def drain(stream, max_bytes):
                body = bytearray()
                while True:
                    chunk = await stream.read(4096)
                    if not chunk: return body.decode('utf-8', errors='replace')
                    body.extend(chunk)
                    if len(body) > max_bytes: raise ValueError('执行输出超过限制，请缩小数据或减少打印')
            tasks = [asyncio.create_task(drain(proc.stdout, limit)), asyncio.create_task(drain(proc.stderr, 4000))]
            try:
                stdout, stderr = await asyncio.wait_for(asyncio.gather(*tasks), seconds)
                await asyncio.wait_for(proc.wait(), 1)
            except asyncio.TimeoutError:
                raise ValueError('隔离执行超时，请简化代码或缩小文件') from None
            finally:
                if proc.returncode is None:
                    try: os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                await proc.wait()
                for task in tasks:
                    if not task.done(): task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            if kind == 'pdf' and proc.returncode:
                raise ValueError('PDF 无法读取；请使用未加密、含文字层的有效 PDF')
            if kind == 'document' and proc.returncode:
                raise ValueError('文件无法读取，请使用未加密的有效 Word 或文本文件')
            return {'stdout': stdout, 'stderr': stderr, 'exit_code': proc.returncode,
                    'elapsed_seconds': round(time.monotonic() - started, 3),
                    'runtime': 'Python standard library; isolated, offline, read-only'}
