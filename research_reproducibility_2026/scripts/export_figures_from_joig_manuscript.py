"""Re-export exact embedded figure image bytes from an authorized final JOIG Word file.

This tool does not train, modify, or produce experimental evidence. The private final
Word file and full raw dataset are not distributed in the public repository.
"""
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from io import BytesIO
import argparse,hashlib,json

FILES=[
'figure_01_endek_dataset_samples.png','figure_02_research_framework.png',
'figure_03_proposed_seam_aware_architecture.png','figure_04_fid_comparison.png',
'figure_05_kid_comparison.png','figure_06_fid_seam_tradeoff.png',
'figure_07_lpips_variability.png','figure_08_conditioning_image_comparison.png',
'figure_09_proposed_vs_baselines_images.png','figure_10_repeated_tile_visualization.png'
]

def export(manuscript,output):
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    with ZipFile(manuscript) as doc:
        for i,name in enumerate(FILES,1):
            b=doc.read(f'word/media/image{i}.png')
            with Image.open(BytesIO(b)) as im:im.verify()
            dst=output/name;dst.write_bytes(b)
            results.append({'figure':i,'file':str(dst),'sha256':hashlib.sha256(b).hexdigest()})
    (output/'JOIG_EXPORT_CHECKSUMS.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print('EXPORTED',len(results),'exact Word images')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--manuscript',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();export(a.manuscript,a.output)
