"""Stdlib document reader, executed ONLY inside the offline read-only sandbox."""
import io
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

MAX_TEXT = 180000
TEXT_FORMATS = {'txt', 'md', 'csv', 'tsv', 'json'}

def decode_text(data):
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        text = data.decode('utf-16')
    else:
        try: text = data.decode('utf-8-sig')
        except UnicodeDecodeError: text = data.decode('gb18030')
    if '\x00' in text or sum(ord(c) < 32 and c not in '\n\r\t\f' for c in text) > max(2, len(text) // 100):
        raise ValueError('文件不是可读取的文本')
    return text

def docx_text(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        if len(names) > 2000 or len(set(names)) != len(names): raise ValueError('Word 文件结构无效')
        if sum(entry.file_size for entry in members) > 24 * 1024**2: raise ValueError('Word 解压后内容过大')
        if '[Content_Types].xml' not in names or 'word/document.xml' not in names:
            raise ValueError('请上传有效的 DOCX 文件')
        if any(entry.flag_bits & 1 for entry in members): raise ValueError('暂不支持加密的 Word 文件')
        if any('vbaproject' in name.lower() for name in names): raise ValueError('请使用不含宏的 DOCX 文件')
        chunks = []
        for name in ['word/document.xml', 'word/footnotes.xml', 'word/endnotes.xml']:
            if name not in names: continue
            info = archive.getinfo(name)
            if info.file_size > 8 * 1024**2: raise ValueError('Word 正文过大')
            xml = archive.read(info)
            check = xml.replace(b'\0', b'').upper()
            if b'<!DOCTYPE' in check or b'<!ENTITY' in check: raise ValueError('Word XML 包含不支持的声明')
            tree = ET.fromstring(xml)
            for paragraph in tree.iter():
                if paragraph.tag.rsplit('}', 1)[-1] != 'p': continue
                text = []
                for element in paragraph.iter():
                    tag = element.tag.rsplit('}', 1)[-1]
                    if tag == 't': text.append(element.text or '')
                    elif tag in ('br', 'cr'): text.append('\n')
                    elif tag == 'tab': text.append('\t')
                if text: chunks.append(''.join(text))
        return '\n\n'.join(chunks)

def extract(data, kind):
    if kind == 'docx': text = docx_text(data)
    elif kind in TEXT_FORMATS: text = decode_text(data)
    else: raise ValueError('不支持的文本格式')
    text = re.sub(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', '', text).replace('\r\n', '\n')
    return {'text': text[:MAX_TEXT], 'truncated': len(text) > MAX_TEXT}

if __name__ == '__main__':
    try:
        result = extract(Path('/input/document').read_bytes(), sys.argv[1])
    except (ValueError, UnicodeError, zipfile.BadZipFile, ET.ParseError, KeyError, RuntimeError):
        print('文件无法读取，请使用未加密的有效 Word 或文本文件', file=sys.stderr)
        sys.exit(2)
    print(json.dumps(result, ensure_ascii=False))
