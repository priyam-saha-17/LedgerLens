"""Local OCR evidence for image-only pages. OCR text is not verified money."""
from functools import lru_cache
import numpy as np
import pypdfium2
from pathlib import Path
import re

TESSDATA=Path(__file__).resolve().parents[1]/'models/ocr/tessdata'

@lru_cache(maxsize=1)
def engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=2,inter_op_num_threads=2)

def _image(path,page_number):
    with pypdfium2.PdfDocument(str(path)) as pdf:
        page=pdf[page_number-1];bitmap=page.render(scale=3.5)
        return np.asarray(bitmap.to_pil().convert('RGB'))

def _words(image,languages):
    import pytesseract
    if not re.fullmatch(r'[A-Za-z_]+(?:\+[A-Za-z_]+)*',languages):raise ValueError('Invalid OCR language selection')
    missing=[code for code in languages.split('+') if not (TESSDATA/f'{code}.traineddata').exists()]
    if missing:raise ValueError(f'OCR language packs are not installed: {missing}; source page requires review')
    data=pytesseract.image_to_data(image,lang=languages,config=f'--tessdata-dir "{TESSDATA}" --psm 11',output_type=pytesseract.Output.DICT)
    result=[]
    for i,text in enumerate(data['text']):
        if not text.strip():continue
        x,y,w,h=(data[k][i] for k in ('left','top','width','height'))
        result.append({'text':text,'confidence':max(0,float(data['conf'][i]))/100,'bbox_pixels':[[x,y],[x+w,y],[x+w,y+h],[x,y+h]],
            'line':(data['block_num'][i],data['par_num'][i],data['line_num'][i]),'order':i})
    return result

def page_evidence(path,page_number,languages='ara+eng'):
    return _words(_image(path,page_number),languages)

def _centres(indices):
    if not len(indices):return []
    groups=np.split(indices,np.where(np.diff(indices)>1)[0]+1)
    return [int(np.mean(g)) for g in groups]

def page_tables(path,page_number,languages='ara+eng'):
    """Recognize the page once; reconstruct ruled tables from their image grid."""
    import cv2
    image=_image(path,page_number);words=_words(image,languages)
    grey=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    binary=cv2.adaptiveThreshold(grey,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,25,15)
    height,width=grey.shape
    horizontal=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(30,width//30),1)))
    vertical=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(25,height//80))))
    grid=cv2.bitwise_or(horizontal,vertical)
    contours,_=cv2.findContours(grid,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    tables=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if w<width*.3 or h<35:continue
        xs=[x+a for a in _centres(np.flatnonzero((vertical[y:y+h,x:x+w]>0).sum(axis=0)>h*.45))]
        ys=[y+a for a in _centres(np.flatnonzero((horizontal[y:y+h,x:x+w]>0).sum(axis=1)>w*.5))]
        if len(xs)<3 or len(ys)<3:continue
        cells=[[[] for _ in range(len(xs)-1)] for _ in range(len(ys)-1)]
        for word in words:
            box=word['bbox_pixels'];cx=(box[0][0]+box[2][0])/2;cy=(box[0][1]+box[2][1])/2
            if xs[0]<cx<xs[-1] and ys[0]<cy<ys[-1]:
                col=int(np.searchsorted(xs,cx)-1);row=int(np.searchsorted(ys,cy)-1);cells[row][col].append(word)
        texts=[];confidences=[]
        for row in cells:
            texts.append([' '.join(word['text'] for word in sorted(cell,key=lambda v:v['order'])) for cell in row])
            confidences.append([min([word['confidence']*100 for word in cell],default=100) for cell in row])
        # Sparse page segmentation can omit short Arabic headings and narrations.
        # Re-read empty, nonblank cells as individual text blocks, without grid lines.
        import pytesseract
        for r in range(len(ys)-1):
            for c in range(len(xs)-1):
                if texts[r][c]:continue
                crop=image[ys[r]+5:ys[r+1]-5,xs[c]+5:xs[c+1]-5]
                if not crop.size:continue
                # Normalize character scale: very large Arabic glyphs can disappear
                # during Tesseract line segmentation at the page render resolution.
                crop=cv2.resize(crop,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
                crop=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
                _,crop=cv2.threshold(crop,160,255,cv2.THRESH_BINARY)
                crop=cv2.copyMakeBorder(crop,10,10,10,10,cv2.BORDER_CONSTANT,value=255)
                data=pytesseract.image_to_data(crop,lang=languages,config=f'--tessdata-dir "{TESSDATA}" --psm 7',output_type=pytesseract.Output.DICT)
                tokens=[i for i,t in enumerate(data['text']) if t.strip()]
                texts[r][c]=' '.join(data['text'][i] for i in tokens)
                confidences[r][c]=min([max(0,float(data['conf'][i])) for i in tokens],default=100)
        tables.append({'cells':texts,'confidence':confidences,'row_boxes':[[xs[0]/3.5,ys[r]/3.5,xs[-1]/3.5,ys[r+1]/3.5] for r in range(len(ys)-1)],'top':y})
    tables.sort(key=lambda t:t['top'])
    return tables,words
