"""Static LUT pretraining and hyperparameter search, using Java backprop code."""
from pathlib import Path
import argparse,subprocess,os,shutil,csv,json
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--home',type=Path,required=True);p.add_argument('--epochs',type=int,default=400)
    args=p.parse_args()
    subprocess.run([__import__('sys').executable,str(ROOT/'prepare_data.py')],check=True)
    cp=str(ROOT/'classes')+os.pathsep+str(args.home.resolve()/'libs/robocode.jar')
    subprocess.run(['java','-cp',cp,'nnrobot.OfflineTrainer',str(ROOT/'data/lut_supervised.csv'),str(ROOT/'offline'),str(args.epochs)],check=True)
    subprocess.run(['java','-cp',cp,'nnrobot.PredictLUT',str(ROOT/'data/lut_supervised.csv'),str(ROOT/'offline/pretrained.nn'),str(ROOT/'offline/predictions.csv')],check=True)
    (ROOT/'models').mkdir(exist_ok=True);shutil.copy2(ROOT/'offline/pretrained.nn',ROOT/'models/pretrained.nn')
    (ROOT/'offline/settings.json').write_text(json.dumps(dict(epochs=args.epochs,hidden=[16,32,64],learning_rates=[.001,.01,.05],momenta=[0,.9],seeds=[0,1,2]),indent=2))
    print('Saved models/pretrained.nn')
if __name__=='__main__':main()
