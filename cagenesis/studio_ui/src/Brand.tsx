/** Minimalist asymmetric orbital mark and CAGenesis wordmark. */
export function BrandMark({animated=false,className=''}:{animated?:boolean;className?:string}){
  return <svg className={`brand-symbol ${animated?'is-animated':''} ${className}`} viewBox="0 0 40 40" fill="none" aria-hidden="true">
    <g className="brand-orbit-a">
      <path d="M31.4 8.8C25.1 4.9 10.5 12.1 6.7 21.2C3.6 28.7 9.4 32.7 17.4 30.3C25.2 28 33.9 19.7 34.2 13.1"/>
      <circle cx="31.5" cy="8.8" r="2.1" className="brand-satellite"/>
    </g>
    <g className="brand-orbit-b">
      <path d="M14.2 6.1C7.6 8.1 12.1 26.8 22.2 33.1C28.7 37.2 32.1 31.7 28.9 22.4C26.7 16 21.8 9.8 17.8 7.1"/>
    </g>
    <circle cx="20.5" cy="20" r="3.1" className="brand-core"/>
  </svg>;
}

export function BrandName(){
  return <span className="brand-wordmark">CAGenesis</span>;
}

export default function Brand({className='',studio=false}:{className?:string;studio?:boolean}){
  return <div className={`brand-lockup ${className}`} aria-label="CAGenesis Studio">
    <BrandMark/>
    <BrandName/>
    {studio&&<span className="brand-studio-label">STUDIO</span>}
  </div>;
}
