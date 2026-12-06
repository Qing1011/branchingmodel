"""Redraw the latest MS/SI figures from packaged numerical results, PNG only."""
import argparse,os,json,hashlib
from pathlib import Path
from package_paths import ROOT,DATA

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--figures',nargs='+',default=['1','2','3','4','5']+[f'S{i}' for i in range(1,13)]);p.add_argument('--out-dir',type=Path,default=ROOT/'generated/figures');a=p.parse_args()
    a.out_dir=a.out_dir.resolve()
    if a.out_dir==ROOT or any(x in a.out_dir.parents or x==a.out_dir for x in [ROOT/'data',ROOT/'codes',ROOT/'notebook']):p.error('Choose an output directory outside the packaged source/input folders.')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'generated/.matplotlib'))
    from figures.render import render
    rows=[]
    for name in a.figures:
        if name not in ['1','2','3','4','5']+[f'S{i}' for i in range(1,13)]:p.error(f'Unknown figure {name}')
        output=render(name,a.out_dir);rows.append(dict(figure=name,path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest()));print(f'Fig{name}: {output}',flush=True)
    (a.out_dir/'render_report.json').write_text(json.dumps(dict(outputs=rows,mode='saved numerical results; portable redraw',schematics='Fig1 and FigS4 copied from clean-document artwork',simulation_rerun=False,training_rerun=False,calibration_refitted=False),indent=2)+'\n')
if __name__=='__main__':main()
