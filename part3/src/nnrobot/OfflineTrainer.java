package nnrobot;
import java.io.*;
import java.nio.file.*;
import java.util.*;
/** Same backprop implementation as the live robot. Usage: CSV OUT EPOCHS */
public final class OfflineTrainer {
    static class Row {double[] x;double y;String split;Row(double[] x,double y,String s){this.x=x;this.y=y;split=s;}}
    static double rmse(NeuralNet net,List<Row> rows){double e=0;for(Row r:rows)e+=Math.pow(net.output_for(r.x)-r.y,2);return Math.sqrt(e/rows.size());}
    public static void main(String[] args)throws Exception {
        File out=new File(args[1]);out.mkdirs();int epochs=Integer.parseInt(args[2]);
        List<Row> train=new ArrayList<>(),val=new ArrayList<>(),test=new ArrayList<>();
        for(String line:Files.readAllLines(Paths.get(args[0]))) {
            if(line.startsWith("x0"))continue;String[] v=line.split(",");double[] x=new double[12];
            for(int i=0;i<12;i++)x[i]=Double.parseDouble(v[i]);Row r=new Row(x,Double.parseDouble(v[12]),v[13]);
            (r.split.equals("train")?train:r.split.equals("val")?val:test).add(r);
        }
        NeuralNet selected=null;String selectedId="";double bestMean=Double.POSITIVE_INFINITY;
        try(PrintWriter summary=new PrintWriter(new File(out,"grid.csv"));PrintWriter curves=new PrintWriter(new File(out,"curves.csv"))) {
            summary.println("hidden,lr,momentum,seed,best_epoch,train_rmse,val_rmse");
            curves.println("hidden,lr,momentum,seed,epoch,train_rmse,val_rmse");
            for(int hidden:new int[]{16,32,64})for(double lr:new double[]{.001,.01,.05})for(double mom:new double[]{0,.9}) {
                NeuralNet[] nets=new NeuralNet[3];double[] errors=new double[3];
                for(int seed=0;seed<3;seed++) {
                    NeuralNet net=new NeuralNet(hidden,lr,mom,seed),best=net.copy();double error=rmse(net,val);int bestEpoch=0;
                    List<Row> order=new ArrayList<>(train);Random rng=new Random(1000+seed);boolean diverged=false;
                    for(int epoch=0;epoch<=epochs;epoch++) {
                        try { if(epoch>0){Collections.shuffle(order,rng);for(Row r:order)net.train(r.x,r.y);} }
                        catch(IllegalStateException failure){diverged=true;break;}
                        double tr=rmse(net,train),va=rmse(net,val);
                        if(!Double.isFinite(tr)||!Double.isFinite(va)){diverged=true;break;}
                        curves.printf(Locale.US,"%d,%.8f,%.1f,%d,%d,%.8f,%.8f%n",hidden,lr,mom,seed,epoch,tr,va);
                        if(va<error){error=va;bestEpoch=epoch;best=net.copy();}
                    }
                    if(diverged){error=Double.POSITIVE_INFINITY;bestEpoch=-1;System.out.println("DIVERGED h="+hidden+" lr="+lr+" momentum="+mom+" seed="+seed);}
                    errors[seed]=error;nets[seed]=best;
                    summary.printf(Locale.US,"%d,%.8f,%.1f,%d,%d,%.8f,%.8f%n",hidden,lr,mom,seed,bestEpoch,rmse(best,train),error);
                    summary.flush();curves.flush();
                }
                double mean=(errors[0]+errors[1]+errors[2])/3;
                if(mean<bestMean) {
                    bestMean=mean;double[] sorted=errors.clone();Arrays.sort(sorted);int representative=0;
                    for(int i=0;i<3;i++)if(errors[i]==sorted[1])representative=i;
                    selected=nets[representative].copy();
                    selectedId=String.format(Locale.US,"%d,%.8f,%.1f,%d",hidden,lr,mom,representative);
                }
            }
        }
        selected.resetMomentum();selected.saveOffline(new File(out,"pretrained.nn").getPath());
        try(PrintWriter p=new PrintWriter(new File(out,"selected.csv"))) {
            p.println("hidden,lr,momentum,seed,train_rmse,val_rmse,test_rmse,mean_val_rmse");
            p.printf(Locale.US,"%s,%.8f,%.8f,%.8f,%.8f%n",selectedId,rmse(selected,train),rmse(selected,val),rmse(selected,test),bestMean);
        }
        System.out.println("Selected "+selectedId+" test RMS="+rmse(selected,test));
    }
}
