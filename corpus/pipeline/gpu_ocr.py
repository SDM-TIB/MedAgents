"""One private GPU process per OCR engine. Emit content-addressed rows over SSH."""
import base64, hashlib, json, os, sys, time
from pathlib import Path
from PIL import Image

MODELS=json.loads(Path('models.json').read_text())
def snapshot(name):
    from huggingface_hub import snapshot_download
    repo,revision=MODELS[name]
    return snapshot_download(repo_id=repo,revision=revision,allow_patterns=['*.json','*.model','*.jinja','*.safetensors','*.txt'])

def engine(name):
    from vllm import LLM,SamplingParams
    from transformers import AutoProcessor
    model=snapshot(name)
    opts=dict(model=model,dtype='bfloat16',seed=20261213,max_num_seqs=72,
              limit_mm_per_prompt={'image':1,'video':0},gpu_memory_utilization=.84,
              max_model_len=18000 if name=='chandra' else 8192 if name=='miner' else 12288,
              max_num_batched_tokens=12288,disable_log_stats=True)
    if name=='miner':
        from mineru_vl_utils import MinerUClient,MinerULogitsProcessor
        llm=LLM(**opts,logits_processors=[MinerULogitsProcessor])
        client=MinerUClient(backend='vllm-engine',vllm_llm=llm,image_analysis=True,use_tqdm=False,batch_size=256)
        return client.batch_two_step_extract
    processor=AutoProcessor.from_pretrained(model)
    llm=LLM(**opts)
    def generate(images,prompts):
        jobs=[]
        for im,prompt in zip(images,prompts,strict=True):
            text=processor.apply_chat_template([dict(role='user',content=[dict(type='image',image=im),dict(type='text',text=prompt)])],tokenize=False,add_generation_prompt=True)
            jobs.append({'prompt':text,'multi_modal_data':{'image':im}})
        config=SamplingParams(temperature=0,max_tokens=12384 if name=='chandra' else 6144,seed=20261213)
        results=llm.generate(jobs,config,use_tqdm=False)
        return [dict(text=r.outputs[0].text,finish=r.outputs[0].finish_reason)for r in results]
    if name=='chandra':
        from chandra.prompts import OCR_LAYOUT_PROMPT
        from chandra.model.util import scale_to_fit
        return lambda images:generate([scale_to_fit(im) for im in images],[OCR_LAYOUT_PROMPT]*len(images))
    from transformers import AutoImageProcessor,AutoModelForObjectDetection
    import torch
    layout=snapshot('layout')
    det=AutoModelForObjectDetection.from_pretrained(layout).cuda().eval()
    ip=AutoImageProcessor.from_pretrained(layout)
    def extract(images):
        pages=[]; crops=[]; prompts=[]; dest=[]
        for start in range(0,len(images),6):
            sub=images[start:start+6]
            with torch.inference_mode():
                out=det(**ip(images=sub,return_tensors='pt').to('cuda'))
                boxes=ip.post_process_object_detection(out,target_sizes=[im.size[::-1]for im in sub],threshold=.45)
            for im,pred in zip(sub,boxes,strict=True):
                blocks=[]; pages.append(blocks)
                for label,box,score in zip(pred['labels'].tolist(),pred['boxes'].tolist(),pred['scores'].tolist(),strict=True):
                    kind=det.config.id2label[label]
                    x,y,u,v=[max(0,min(round(k),cap)) for k,cap in zip(box,im.size*2)]
                    if u<=x or v<=y:continue
                    blocks.append(dict(type=kind,box=[x,y,u,v],score=round(score,5)))
                if not blocks:blocks.append(dict(type='whole_page_fallback',box=[0,0,*im.size]))
                for block in blocks:
                    kind=block['type']
                    if kind in {'image','figure','header_image','footer_image'}:continue
                    patch=im.crop(block['box'])
                    if min(patch.size)<4:continue
                    if min(patch.size)<32:patch=patch.resize(tuple(round(i*32/min(patch.size)) for i in patch.size))
                    prompt={'table':'Table Recognition:','display_formula':'Formula Recognition:','formula':'Formula Recognition:','chart':'Chart Recognition:','seal':'Seal Recognition:'}.get(kind,'OCR:')
                    crops.append(patch);prompts.append(prompt);dest.append(block)
        for start in range(0,len(dest),192):
            for block,text in zip(dest[start:start+192],generate(crops[start:start+192],prompts[start:start+192]),strict=True):
                block.update(text)
        return pages
    return extract

def main(name):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    print('CC device',torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,flush=True)
    paths=sorted(Path('images').glob('*.webp'))
    assert paths
    predict=engine(name)
    n=0
    while n<len(paths):
        size=4 if n==0 else {'miner':24,'paddle':24,'chandra':128}[name]
        batch=paths[n:n+size]
        for p in batch:assert hashlib.sha256(p.read_bytes()).hexdigest()==p.stem
        images=[Image.open(p).convert('RGB') for p in batch]
        t=time.monotonic()
        results=predict(images)
        for p,im,result in zip(batch,images,results,strict=True):
            row=dict(model=name,image_sha256=p.stem,size=im.size,result=result)
            print('CC_ROW '+base64.b64encode(json.dumps(row,ensure_ascii=False).encode()).decode(),flush=True)
        n+=len(batch)
        print('CC batch',name,n,len(paths),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main(sys.argv[1])
