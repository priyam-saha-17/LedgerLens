"""Synthetic Arabic statement fixtures for digital/OCR regression checks."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('.runtime/matplotlib').resolve()))
from fpdf import FPDF
import matplotlib
import pypdfium2

def create(directory=Path('.runtime/fixtures')):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    font=Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'
    def document(path,arabic_digits):
        pdf=FPDF();pdf.add_page();pdf.add_font('Document',fname=str(font));pdf.set_font('Document',size=10);pdf.set_text_shaping(True)
        pdf.set_xy(15,15);pdf.cell(180,10,'بنك تجريبي — كشف حساب اصطناعي',align='R')
        metadata=[('اسم صاحب الحساب','عميل تجريبي'),('رقم الحساب','DEMO-AED-001'),('العملة','AED'),('الدولة','UAE'),
            ('الفترة','01/01/2024 - 31/01/2024'),('الرصيد الافتتاحي','1,000.00'),('الرصيد الختامي','5,500.00')]
        y=35
        for label,value in metadata:
            for x,w,text in [(15,90,value),(105,90,label)]:
                pdf.rect(x,y,w,10);pdf.set_xy(x+2,y+1);pdf.cell(w-4,8,text,align='R')
            y+=10
        y+=15;widths=[35,30,30,50,35]
        rows=[['الرصيد','دائن','مدين','الوصف','التاريخ'],
              ['6,000.00','5,000.00','','راتب شهري','01/01/2024'],
              ['5,500.00','','500.00','إيجار شهري','02/01/2024']]
        mapping=str.maketrans('0123456789','٠١٢٣٤٥٦٧٨٩')
        for i,row in enumerate(rows):
            x=15
            for w,text in zip(widths,row):
                if arabic_digits and i>0:text=text.translate(mapping)
                pdf.rect(x,y,w,12);pdf.set_xy(x+1,y+1);pdf.cell(w-2,10,text,align='R');x+=w
            y+=12
        pdf.output(path)
    digital=directory/'arabic_aed_digital.pdf';latin=directory/'arabic_aed_latin_digits.pdf'
    document(digital,True);document(latin,False)
    image=directory/'arabic_aed_scan.png'
    with pypdfium2.PdfDocument(str(latin)) as doc:doc[0].render(scale=3).to_pil().save(image)
    scanned=directory/'arabic_aed_scanned.pdf';pdf=FPDF();pdf.add_page();pdf.image(str(image),x=0,y=0,w=210,h=297);pdf.output(scanned)
    return {'digital':digital,'scanned':scanned}

if __name__=='__main__':
    for key,path in create().items():print(key,path)
