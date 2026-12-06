package nnrobot;
import java.io.*;
import java.nio.file.*;
import java.util.*;
/** Auditable predictions for recomputing RMS without trusting a summary file. */
public final class PredictLUT {
    public static void main(String[] args)throws Exception {
        NeuralNet net=new NeuralNet(1,.01,0,0);net.load(args[1]);
        try(PrintWriter out=new PrintWriter(args[2])) {
            out.println("split,state,visits,target,prediction,squared_error");
            for(String line:Files.readAllLines(Paths.get(args[0]))) {
                if(line.startsWith("x0"))continue;String[] v=line.split(",");double[] x=new double[12];
                for(int i=0;i<12;i++)x[i]=Double.parseDouble(v[i]);
                double y=Double.parseDouble(v[12]),prediction=net.output_for(x);
                out.printf(Locale.US,"%s,%s,%s,%.12f,%.12f,%.12f%n",v[13],v[14],v[15],y,prediction,Math.pow(y-prediction,2));
            }
        }
    }
}
