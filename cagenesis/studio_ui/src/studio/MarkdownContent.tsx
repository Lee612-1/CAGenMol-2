import {useRef,useState} from 'react';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {Check,Copy,Download,ExternalLink,Table as TableIcon,ZoomIn} from 'lucide-react';
import {t} from '../i18n';

const MD_PLUGINS = [remarkGfm];

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to execCommand fallback (required on plain-HTTP intranet origins)
  }
  try {
    const el = document.createElement('textarea');
    el.value = text;
    el.setAttribute('readonly', '');
    el.style.position = 'fixed';
    el.style.top = '-9999px';
    el.style.left = '-9999px';
    el.style.opacity = '0';
    document.body.appendChild(el);
    el.focus();
    el.select();
    el.setSelectionRange(0, text.length);
    const ok = document.execCommand('copy');
    document.body.removeChild(el);
    return ok;
  } catch {
    return false;
  }
}

function isSafeLocalImage(src?: string): boolean {
  if (!src) return false;
  return (
    src.startsWith('/api/studio/artifacts/') ||
    src.startsWith('/api/studio/images/') ||
    src.startsWith('/api/studio/molecule.svg')
  );
}

function extractNodeText(node: any): string {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(extractNodeText).join('');
  if (typeof node === 'object' && node.props && 'children' in node.props) {
    return extractNodeText(node.props.children);
  }
  return '';
}

function tableToTsv(tableEl: HTMLTableElement): string {
  const rows = Array.from(tableEl.querySelectorAll('tr'));
  return rows
    .map(tr =>
      Array.from(tr.querySelectorAll('th,td'))
        .map(cell => (cell.textContent || '').replace(/\s+/g, ' ').trim().replace(/\t/g, ' '))
        .join('\t')
    )
    .join('\n');
}

function tableToMarkdown(tableEl: HTMLTableElement): string {
  const rows = Array.from(tableEl.querySelectorAll('tr')).map(tr =>
    Array.from(tr.querySelectorAll('th,td')).map(cell =>
      (cell.textContent || '').replace(/\s+/g, ' ').trim().replace(/\|/g, '\\|')
    )
  );
  if (!rows.length) return '';
  const width = Math.max(...rows.map(r => r.length));
  const pad = (r: string[]) => Array.from({length: width}, (_, i) => r[i] ?? '');
  const header = pad(rows[0]);
  const sep = Array.from({length: width}, () => '---');
  const body = rows.slice(1).map(pad);
  const line = (r: string[]) => `| ${r.join(' | ')} |`;
  return [line(header), line(sep), ...body.map(line)].join('\n');
}

function CodeBlock({children}: {children: any}) {
  const [copied, setCopied] = useState(false);
  const child = Array.isArray(children) ? children[0] : children;
  const className = typeof child?.props?.className === 'string' ? child.props.className : '';
  const langMatch = /language-([\w+-]+)/.exec(className);
  const lang = langMatch ? langMatch[1] : '';
  const rawCode = extractNodeText(children).replace(/\n$/, '');

  async function onCopy() {
    if (await copyTextToClipboard(rawCode)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  }

  return (
    <div className="md-code-block">
      <div className="md-block-bar">
        <span className="md-block-lang">{lang || 'code'}</span>
        <button type="button" className="md-copy-btn" onClick={onCopy} title={t('复制代码')}>
          {copied ? <Check size={12} /> : <Copy size={12} />}
          <span>{copied ? t('已复制') : t('复制')}</span>
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  );
}

function TableBlock({children, ...props}: any) {
  const tableRef = useRef<HTMLTableElement>(null);
  const [copiedKind, setCopiedKind] = useState<'' | 'tsv' | 'md'>('');

  async function copyAs(kind: 'tsv' | 'md') {
    if (!tableRef.current) return;
    const text = kind === 'tsv' ? tableToTsv(tableRef.current) : tableToMarkdown(tableRef.current);
    if (await copyTextToClipboard(text)) {
      setCopiedKind(kind);
      setTimeout(() => setCopiedKind(''), 1800);
    }
  }

  return (
    <div className="md-table-card">
      <div className="md-block-bar">
        <span className="md-block-lang"><TableIcon size={11} /> {t('数据表')}</span>
        <div className="md-bar-actions">
          <button type="button" className="md-copy-btn" onClick={() => copyAs('tsv')} title={t('复制为制表符表格（可直接粘贴到 Excel）')}>
            {copiedKind === 'tsv' ? <Check size={12} /> : <Copy size={12} />}
            <span>{copiedKind === 'tsv' ? t('已复制') : t('复制表格')}</span>
          </button>
          <button type="button" className="md-copy-btn" onClick={() => copyAs('md')} title={t('复制 Markdown 表格')}>
            {copiedKind === 'md' ? <Check size={12} /> : <Copy size={12} />}
            <span>{copiedKind === 'md' ? t('已复制') : 'MD'}</span>
          </button>
        </div>
      </div>
      <div className="md-table-wrap">
        <table ref={tableRef} {...props}>{children}</table>
      </div>
    </div>
  );
}

export default function MarkdownContent({
  content,
  onZoomImage,
}: {
  content: string;
  onZoomImage?: (img: {src: string; title?: string; downloadUrl?: string}) => void;
}) {
  return (
    <Markdown
      remarkPlugins={MD_PLUGINS}
      components={{
        a: ({children, href, ...props}: any) => {
          const isArtifact = typeof href === 'string' && href.startsWith('/api/studio/artifacts/');
          if (isArtifact) {
            return (
              <a className="md-artifact-link" href={href} download target="_blank" rel="noopener noreferrer" {...props}>
                <Download size={12} />
                <span>{children}</span>
              </a>
            );
          }
          return <a href={href} {...props} target="_blank" rel="noopener noreferrer">{children}</a>;
        },
        pre: ({children}: any) => <CodeBlock>{children}</CodeBlock>,
        table: ({children, ...props}: any) => <TableBlock {...props}>{children}</TableBlock>,
        img: ({src, alt}: any) => {
          const safeSrc = typeof src === 'string' ? src : '';
          if (isSafeLocalImage(safeSrc)) {
            const isArtifact = safeSrc.startsWith('/api/studio/artifacts/');
            return (
              <span className="md-inline-figure">
                <img
                  src={safeSrc}
                  alt={alt || t('分子结构与图表')}
                  loading="lazy"
                  onClick={() => onZoomImage?.({src: safeSrc, title: alt || undefined, downloadUrl: isArtifact ? safeSrc : undefined})}
                />
                <span className="md-figure-bar">
                  <span className="md-figure-cap">{alt || ''}</span>
                  <span className="md-figure-actions">
                    {onZoomImage && (
                      <button type="button" className="md-copy-btn" onClick={() => onZoomImage({src: safeSrc, title: alt || undefined, downloadUrl: isArtifact ? safeSrc : undefined})}>
                        <ZoomIn size={12} /><span>{t('放大')}</span>
                      </button>
                    )}
                    {isArtifact && (
                      <a className="md-copy-btn" href={safeSrc} download>
                        <Download size={12} /><span>{t('下载')}</span>
                      </a>
                    )}
                  </span>
                </span>
              </span>
            );
          }
          if (safeSrc.startsWith('http://') || safeSrc.startsWith('https://')) {
            return (
              <a className="md-external-img-link" href={safeSrc} target="_blank" rel="noopener noreferrer">
                <ExternalLink size={12} />
                <span>{alt || t('外部图片链接')}</span>
              </a>
            );
          }
          return null;
        },
      }}
    >
      {content}
    </Markdown>
  );
}
