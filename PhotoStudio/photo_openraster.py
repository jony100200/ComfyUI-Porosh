"""Bounded flat OpenRaster interchange. Native composition bakes nonportable edits."""
import base64
import io
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from .photo_io import encode_bytes, decode_bytes, encode_png
from .photo_layers import compose, MAX_LAYERS, MAX_TOTAL_PIXELS
from ..AlphaStudio.alpha_core import MAX_PIXELS

MIME=b'image/openraster'
LIMIT=48*1024*1024
MODES={x:'svg:'+('src-over' if x=='normal' else x) for x in ('normal','multiply','screen','overlay','darken','lighten','difference')}
REVERSE={v:k for k,v in MODES.items()}

def geometry(w,h):
    if not 0<w*h<=MAX_PIXELS or min(w,h)<1 or max(w,h)>4096:raise ValueError('Invalid ORA canvas')
    return w,h

def export_ora(layers,w,h):
    geometry(w,h)
    root=ET.Element('image',{'w':str(w),'h':str(h),'version':'0.0.3','name':'Porosh Photo Studio'})
    stack=ET.SubElement(root,'stack')
    buf=io.BytesIO();total=0
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('mimetype',MIME,compress_type=zipfile.ZIP_STORED)
        for i,l in reversed(list(enumerate(layers))):
            if l.get('blend','normal') not in MODES:raise ValueError('Blend mode not supported by ORA export')
            raster=compose([{**l,'opacity':1,'visible':True,'blend':'normal'}],w,h)
            yy,xx=np.nonzero(raster[...,3]>0)
            x=int(xx.min()) if xx.size else 0;y=int(yy.min()) if yy.size else 0
            cropped=raster[y:int(yy.max())+1,x:int(xx.max())+1] if yy.size else np.zeros((1,1,4),np.float32)
            total+=cropped.shape[0]*cropped.shape[1]
            if total>MAX_TOTAL_PIXELS:raise ValueError('Baked ORA layers exceed source pixel budget')
            path=f'data/layer{i}.png'
            z.writestr(path,encode_bytes(cropped,'RGBA',8))
            ET.SubElement(stack,'layer',{'name':str(l.get('name','Layer'))[:80],'src':path,'x':str(x),'y':str(y),'opacity':str(l.get('opacity',1)),'visibility':'visible' if l.get('visible',True) else 'hidden','composite-op':MODES[l.get('blend','normal')]})
        z.writestr('stack.xml',ET.tostring(root,encoding='utf-8',xml_declaration=True))
        merged=compose(layers,w,h)
        z.writestr('mergedimage.png',encode_bytes(merged,'RGBA',8))
    if buf.tell()>LIMIT:raise ValueError('ORA export exceeds 48 MiB')
    return base64.b64encode(buf.getvalue()).decode('ascii')

def import_ora(value):
    if not isinstance(value,str) or len(value)>LIMIT*4//3+4:raise ValueError('ORA exceeds 48 MiB')
    raw=base64.b64decode(value,validate=True)
    if len(raw)>LIMIT:raise ValueError('ORA exceeds 48 MiB')
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            infos=z.infolist()
            if len(infos)>64 or len({i.filename for i in infos})!=len(infos) or sum(i.file_size for i in infos)>LIMIT*2:raise ValueError('ORA archive exceeds budget or contains duplicates')
            def read(path,limit):
                if not isinstance(path,str) or not path or path.startswith('/') or '\\' in path or '..' in path.split('/'):raise ValueError('Invalid ORA member path')
                if z.getinfo(path).file_size>limit:raise ValueError('ORA member exceeds budget')
                return z.read(path)
            if read('mimetype',64)!=MIME:raise ValueError('Not an OpenRaster document')
            xml=read('stack.xml',256*1024)
            if b'<!' in xml or b'\x00' in xml:raise ValueError('Unsupported XML declaration')
            root=ET.fromstring(xml)
            if root.tag!='image' or len(root)!=1 or root[0].tag!='stack':raise ValueError('Expected flat ORA stack')
            w,h=geometry(int(root.attrib['w']),int(root.attrib['h']))
            stack=root[0]
            if not 1<=len(stack)<=MAX_LAYERS:raise ValueError('Use one to eight ORA layers')
            result=[];total=0
            for e in reversed(list(stack)):
                if e.tag!='layer' or len(e):raise ValueError('Nested ORA groups are not supported')
                mode=REVERSE.get(e.get('composite-op','svg:src-over'))
                if mode is None:raise ValueError('Unsupported ORA blend mode')
                a=decode_bytes(read(e.attrib['src'],LIMIT),'RGBA',MAX_PIXELS)
                sh,sw=a.shape[:2];total+=sh*sw
                if total>MAX_TOTAL_PIXELS:raise ValueError('ORA exceeds source pixel budget')
                x=int(e.get('x','0'));y=int(e.get('y','0'));opacity=float(e.get('opacity','1'))
                if not -4096<=x<=4096 or not -4096<=y<=4096 or not 0<=opacity<=1:raise ValueError('Invalid ORA layer transform')
                result.append({'image':encode_png(a,'RGBA',8),'name':e.get('name','Layer')[:80],'width':sw,'height':sh,'x':x,'y':y,'rotation':0,'opacity':opacity,'blend':mode,'visible':e.get('visibility','visible')!='hidden','flip_h':False,'flip_v':False,'source_pixels':sw*sh,'adjustments':[]})
            return {'width':w,'height':h,'layers':result}
    except (zipfile.BadZipFile,ET.ParseError,RuntimeError,KeyError,NotImplementedError) as exc:
        raise ValueError('Invalid or unsupported ORA archive') from exc
