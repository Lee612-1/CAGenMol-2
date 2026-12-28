import {Lock} from 'lucide-react';
import {t} from '../i18n';
import {SaliencyPayload} from './api';

export default function PureLLRHeatmap({data,compact=false}:{data:SaliencyPayload;compact?:boolean}){
  const tokens = data.token_saliency || [];
  if(!tokens.length && !data.saliency_svg) return null;
  const maxAbs = Math.max(0.75, ...tokens.map(tok => Math.abs(tok.llr)));

  function chipStyle(llr:number, isCore:boolean){
    if(isCore) return undefined;
    const norm = Math.max(-1, Math.min(1, llr / maxAbs));
    if(norm > 0.14){
      const alpha = Math.round(12 + norm * 28);
      return {background:`color-mix(in srgb, var(--rose) ${alpha}%, var(--panel))`, borderColor:`color-mix(in srgb, var(--rose) ${Math.min(60, alpha+20)}%, var(--line))`};
    }
    if(norm < -0.14){
      const alpha = Math.round(10 + Math.abs(norm) * 22);
      return {background:`color-mix(in srgb, var(--accent) ${alpha}%, var(--panel))`, borderColor:`color-mix(in srgb, var(--accent) ${Math.min(50, alpha+16)}%, var(--line))`};
    }
    return undefined;
  }

  const coreCount = tokens.filter(x => x.is_core).length;
  const windows = data.top_windows || [];

  return <div className={`llr-heatmap ${compact?'is-compact':''}`}>
    <div className="llr-head">
      <div className="llr-title">
        <b>{t('Pure LLR 编辑位点分析')}</b>
        {data.protect_core_mode && data.protect_core_mode !== 'none' && (
          <span className="llr-mode-pill"><Lock size={11}/>{data.protect_core_mode.toUpperCase()}</span>
        )}
      </div>
      <div className="llr-stats">
        {coreCount > 0 && <span>{coreCount}/{tokens.length} {t('核心保护')}</span>}
      </div>
    </div>

    {data.saliency_svg && !compact && (
      <div className="llr-2d-stage">
        <div className="llr-svg-canvas" dangerouslySetInnerHTML={{__html: data.saliency_svg}}/>
        <div className="llr-2d-meta">
          <div className="llr-legend">
            <span><i className="sw high"/>{t('与目标冲突（高 Pure LLR）')}</span>
            <span><i className="sw low"/>{t('与目标相容（负 Pure LLR）')}</span>
            <span><i className="sw core"/>{t('锁定核心骨架')}</span>
          </div>
          {windows.length > 0 && (
            <div className="llr-windows">
              {windows.map((w,i)=>{
                const raw = w.mean_llr ?? w.llr ?? 0;
                return <span key={i} className="llr-win-chip">
                  <code>{w.tokens.join('')}</code>
                  <small>LLR {raw >= 0 ? '+' : ''}{raw.toFixed(2)}</small>
                  {(w.alert_bonus ?? 0) > 0 && <small className="alert-tag">{t('警报优先')}</small>}
                </span>;
              })}
            </div>
          )}
        </div>
      </div>
    )}

    {tokens.length > 0 && (
      <details className="llr-token-details" open={!data.saliency_svg && !compact}>
        <summary>{t('SAFE 序列位点得分')} ({tokens.length})</summary>
        <div className="llr-tokens" aria-label={t('Pure LLR SAFE 序列显著性图')}>
          {tokens.map(tok => (
            <span
              key={tok.index}
              className={`llr-tok${tok.is_core?' is-core':''}${tok.selected?' is-selected':''}${tok.is_alert?' is-alert':''}`}
              style={chipStyle(tok.llr, tok.is_core)}
              title={`#${tok.index} "${tok.token}" | Pure LLR = ${tok.llr >= 0 ? '+' : ''}${tok.llr.toFixed(3)}${tok.is_core?' · Core Locked':''}${tok.is_alert?' · Alert':''}${tok.selected?' · Selected':''}`}
            >
              <code>{tok.token}</code>
              <small>{tok.is_core ? 'Core' : (tok.llr >= 0 ? '+' : '') + tok.llr.toFixed(1)}</small>
            </span>
          ))}
        </div>
      </details>
    )}
  </div>;
}
