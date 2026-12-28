import {useEffect, useState} from 'react';
import {Check, KeyRound, Trash2, X} from 'lucide-react';
import {t} from '../i18n';
import {api, LocalApiConfig} from './api';

export default function ApiSettingsModal({
  onClose,
  onSaved,
}:{
  onClose: () => void;
  onSaved: (cfg: LocalApiConfig) => void;
}) {
  const [cfg, setCfg] = useState<LocalApiConfig | null>(null);
  const [baseUrl, setBaseUrl] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [model, setModel] = useState('');
  const [reasoning, setReasoning] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [savedOk, setSavedOk] = useState(false);

  useEffect(() => {
    api<LocalApiConfig>('/studio/config')
      .then(data => {
        setCfg(data);
        setBaseUrl(data.base_url || '');
        setModel(data.model || '');
        setReasoning(data.reasoning_effort || '');
      })
      .catch(e => setError(String(e)));
  }, []);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError('');
    setSavedOk(false);
    try {
      const payload: Record<string, unknown> = {
        base_url: baseUrl.trim(),
        model: model.trim(),
        reasoning_effort: reasoning.trim(),
      };
      if (apiKey.trim()) payload.api_key = apiKey.trim();
      const updated = await api<LocalApiConfig>('/studio/config', payload, 'POST');
      setCfg(updated);
      setApiKey('');
      setSavedOk(true);
      onSaved(updated);
      setTimeout(() => onClose(), 450);
    } catch (err) {
      setError(String(err));
    } finally {
      setSaving(false);
    }
  }

  async function clearKey() {
    setSaving(true);
    setError('');
    try {
      const updated = await api<LocalApiConfig>('/studio/config', {clear_api_key: true}, 'POST');
      setCfg(updated);
      setApiKey('');
      onSaved(updated);
    } catch (err) {
      setError(String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="info-backdrop" onClick={onClose}>
      <section
        className="info-panel api-settings-modal"
        role="dialog"
        aria-modal="true"
        aria-label={t('API 配置')}
        onClick={e => e.stopPropagation()}
      >
        <button type="button" className="icon-button info-close" aria-label={t('关闭')} onClick={onClose}>
          <X size={18}/>
        </button>
        <div className="api-modal-head">
          <h2><KeyRound size={18}/> {t('自定义 LLM API 配置（BYOK）')}</h2>
          <p className="small muted">
            {t('CAGenesis 不内置任何 API Key 或代理地址。请填写您自己的 OpenAI 兼容接口（如 OpenAI、DeepSeek、OpenRouter、本地 vLLM/Ollama），配置仅保存在本机')}
            {cfg?.config_path ? <> <code>{cfg.config_path}</code></> : null}。
          </p>
        </div>

        <form className="api-settings-form" onSubmit={save}>
          <label>
            <span>API Base URL</span>
            <input
              type="url"
              required
              value={baseUrl}
              onChange={e => setBaseUrl(e.target.value)}
              placeholder="https://api.openai.com/v1"
            />
          </label>

          <label>
            <span>API Key {cfg?.has_api_key && <small className="muted">({t('当前已保存')}: {cfg.api_key_hint})</small>}</span>
            <input
              type="password"
              value={apiKey}
              onChange={e => setApiKey(e.target.value)}
              placeholder={cfg?.has_api_key ? t('留空保持当前 Key，或粘贴新 Key 覆盖') : 'sk-...'}
              autoComplete="off"
            />
          </label>

          <div className="api-row-2">
            <label>
              <span>{t('模型名称')}</span>
              <input
                type="text"
                required
                value={model}
                onChange={e => setModel(e.target.value)}
                placeholder="gpt-4o / deepseek-chat"
              />
            </label>
            <label>
              <span>Reasoning Effort ({t('可选')})</span>
              <select value={reasoning} onChange={e => setReasoning(e.target.value)}>
                <option value="">{t('默认（不传）')}</option>
                <option value="low">low</option>
                <option value="medium">medium</option>
                <option value="high">high</option>
              </select>
            </label>
          </div>

          {error && <div className="error" role="alert">{error}</div>}

          <div className="api-modal-actions">
            {cfg?.has_api_key && (
              <button type="button" className="button secondary" disabled={saving} onClick={clearKey}>
                <Trash2 size={14}/> {t('清除 Key')}
              </button>
            )}
            <div style={{flex: 1}}/>
            <button type="button" className="button secondary" onClick={onClose}>{t('取消')}</button>
            <button type="submit" className="button primary" disabled={saving || !baseUrl.trim() || !model.trim()}>
              {savedOk ? <><Check size={14}/> {t('已保存')}</> : t('保存并启用')}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}
