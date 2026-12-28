import {authHeaders} from '../authClient';
import {t} from '../i18n';

export const DOCUMENT_EXTENSIONS=['pdf','doc','docx','txt','md','markdown','csv','tsv','json','sdf','mol','smi'];
export const IMAGE_EXTENSIONS=['png','jpg','jpeg','webp'];
export const STRUCTURE_EXTENSIONS=['pdb','cif','mmcif'];
export const DOCUMENT_ACCEPT=DOCUMENT_EXTENSIONS.map(e=>'.'+e).join(',');
export const IMAGE_ACCEPT='image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp';
export const fileExtension=(file:File)=>file.name.toLowerCase().split('.').pop()||'';

export async function uploadAttachment<T>(route:string,file:File):Promise<T>{
  const body=new FormData();body.append('file',file);
  const response=await fetch('/api'+route,{method:'POST',body,headers:await authHeaders()});
  const value=await response.json().catch(()=>({detail:t('文件上传失败，请稍后重试')}));
  if(!response.ok)throw Error(typeof value.detail==='string'?t(value.detail):t('文件上传失败，请稍后重试'));
  return value as T;
}
