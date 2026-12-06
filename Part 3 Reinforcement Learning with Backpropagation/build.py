"""Compile against Classic Robocode. Python 3.11+, JDK 17 recommended."""
from pathlib import Path
import argparse, os, shutil, subprocess
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--home',type=Path,required=True);p.add_argument('--ecj',type=Path)
    args=p.parse_args();jar=args.home.resolve()/'libs/robocode.jar'
    if not jar.is_file():raise SystemExit(f'Not a Classic Robocode installation: {jar}')
    java_home=os.environ.get('JAVA_HOME');javac=str(Path(java_home)/'bin'/('javac.exe' if os.name=='nt' else 'javac')) if java_home else 'javac'
    compiler=['java','-jar',str(args.ecj.resolve()),'-17'] if args.ecj else [javac,'--release','17']
    classes=ROOT/'classes';classes.mkdir(exist_ok=True);runner=ROOT/'runner';runner.mkdir(exist_ok=True)
    sources=[str(x) for x in sorted((ROOT/'src/nnrobot').glob('*.java'))]
    subprocess.run(compiler+['-cp',str(jar),'-d',str(classes)]+sources,check=True)
    subprocess.run(compiler+['-cp',str(jar),'-d',str(runner),str(ROOT/'src/RunBattle.java')],check=True)
    # Some legacy installations have an incompatible precompiled sample.
    if (args.home/'robots/sample/SpinBot.java').is_file():
        target=ROOT/'sample_classes';target.mkdir(exist_ok=True)
        subprocess.run(compiler+['-cp',str(jar),'-d',str(target),str(args.home/'robots/sample/SpinBot.java')],check=True)
    subprocess.run(['java','-cp',str(classes)+os.pathsep+str(jar),'nnrobot.NNChecks'],check=True)
    print('BUILD AND CHECKS PASSED')
if __name__=='__main__':main()
