package nnrobot;
import java.nio.file.*;
import java.util.*;
public final class NNChecks {
    static void check(boolean ok,String message){if(!ok)throw new AssertionError(message);}
    static double loss(NeuralNet n,double[] x,double y){return Math.pow((n.output_for(x)-y)/NeuralNet.SCALE,2)/2;}
    public static void main(String[] args)throws Exception {
        NeuralNet net=new NeuralNet(4,1e-5,0,2);double[] x=Features.input(Features.state(80,70,300,.4,100,800,600),2);
        double[] initial=net.parameters();double target=3;net.train(x,target);double[] trained=net.parameters();
        double maximum=0;
        for(int i=0;i<initial.length;i++) {
            double[] p=initial.clone();p[i]+=1e-5;net.parameters(p);double plus=loss(net,x,target);
            p[i]-=2e-5;net.parameters(p);double minus=loss(net,x,target);
            double numerical=(plus-minus)/2e-5,analytic=(initial[i]-trained[i])/1e-5;
            maximum=Math.max(maximum,Math.abs(numerical-analytic));
        }
        check(maximum<1e-6,"Finite-difference gradient check");
        net.parameters(initial);
        double[] near=Features.state(80,70,301,.4,100,800,600);
        check(x[2]!=near[2],"Continuous distance was quantized");
        double[] b=Features.state(80,70,300,.4+2*Math.PI,100,800,600);
        check(Math.abs(x[3]-b[3])<1e-12 && Math.abs(x[4]-b[4])<1e-12,"Angular continuity");
        Replay.Transition terminal=new Replay.Transition(new double[6],0,-10,null,true);
        check(Replay.target(net,terminal,.99)==-10,"Terminal bootstrap must be zero");
        Replay memory=new Replay(4,0);
        for(int i=0;i<7;i++){double[] result=memory.learn(net,terminal,.95);check(result[1]==Math.min(4,i+1),"Replay updates/warm-up");}
        check(memory.size()==4,"Replay capacity");
        NeuralNet fitted=new NeuralNet(8,.01,.9,0);double start=loss(fitted,x,4);
        for(int i=0;i<2000;i++)fitted.train(x,4);
        check(loss(fitted,x,4)<start*.01,"Backprop must reduce supervised loss");
        Path path=Files.createTempFile("nn-check",".nn");fitted.saveOffline(path.toString());
        NeuralNet restored=new NeuralNet(1,.1,0,1);restored.load(path.toString());
        check(Arrays.equals(fitted.parameters(),restored.parameters()),"Weight save/load");
        fitted.train(x,5);restored.train(x,5);
        check(Arrays.equals(fitted.parameters(),restored.parameters()),"Momentum save/load");
        double[] before=restored.parameters();Files.write(path,new byte[]{0,1,2});
        try{restored.load(path.toString());throw new AssertionError("Corrupt model accepted");}catch(java.io.IOException expected){}
        check(Arrays.equals(before,restored.parameters()),"Atomic failed load");Files.delete(path);
        System.out.println("PASS: all-parameter gradients (max error "+maximum+"), continuous features, cyclic bearing, terminal targets, replay eviction/update counts, learning, weights/momentum persistence, corrupt-file rejection");
    }
}
