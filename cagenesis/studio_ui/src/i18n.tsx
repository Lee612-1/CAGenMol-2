import {createContext,useContext,useLayoutEffect,useState,ReactNode} from 'react';
import {Globe2,Sun,Moon} from 'lucide-react';
import catalog from './translations.json';

export type Locale = 'zh' | 'en' | 'ja';
const isLocale = (v: string | null): v is Locale => v === 'zh' || v === 'en' || v === 'ja';
const saved = localStorage.getItem('cagenesis-language');
let language: Locale = isLocale(saved)
  ? saved
  : (navigator.language.startsWith('ja') ? 'ja' : navigator.language.startsWith('zh') ? 'zh' : 'en');

const dict: Record<string, string[]> = catalog as Record<string, string[]>;

export function t(key: string, args: unknown[] = []): string {
  const value = language === 'zh' ? key : (dict[key]?.[language === 'en' ? 0 : 1] ?? key);
  return value.replace(/\{(\d+)\}/g, (s, i) => (args[+i] === undefined ? s : String(args[+i])));
}

export function locale(): Locale {
  return language;
}

const Context = createContext({
  language,
  setLanguage: (_: Locale) => {},
  theme: 'light',
  toggleTheme: () => {},
});

export function Preferences({children}: {children: ReactNode}) {
  const [lang, setLang] = useState<Locale>(language);
  const [theme, setTheme] = useState(() =>
    localStorage.getItem('cagenesis-theme') ||
    (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')
  );
  language = lang;

  useLayoutEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : lang;
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name=theme-color]')?.setAttribute('content', theme === 'dark' ? '#101012' : '#fafbfd');
    localStorage.setItem('cagenesis-language', lang);
    localStorage.setItem('cagenesis-theme', theme);
  }, [lang, theme]);

  return (
    <Context.Provider value={{
      language: lang,
      setLanguage: (v: Locale) => { if (isLocale(v)) setLang(v); },
      theme,
      toggleTheme: () => setTheme(v => (v === 'light' ? 'dark' : 'light')),
    }}>
      {children}
    </Context.Provider>
  );
}

export const usePreferences = () => useContext(Context);

export function PreferenceControls() {
  const {language: lang, setLanguage, theme, toggleTheme} = usePreferences();
  return (
    <div className="preference-controls">
      <label className="language-control">
        <Globe2 size={15}/>
        <select aria-label="Language / 语言 / 言語" value={lang} onChange={e => setLanguage(e.target.value as Locale)}>
          <option value="en">EN</option>
          <option value="zh">中文</option>
          <option value="ja">日本語</option>
        </select>
      </label>
      <button
        type="button"
        className="theme-control"
        title={t(theme === 'light' ? '切换夜间模式' : '切换日间模式')}
        aria-label={t(theme === 'light' ? '切换夜间模式' : '切换日间模式')}
        onClick={toggleTheme}
      >
        {theme === 'light' ? <Moon size={17}/> : <Sun size={17}/>}
      </button>
    </div>
  );
}
