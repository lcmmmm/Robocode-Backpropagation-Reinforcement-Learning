package nnrobot;
import java.io.*;
import java.util.*;
import robocode.RobocodeFileOutputStream;
/** 12-H-1 tanh/linear Q regressor; targets and outputs use original Q units. */
public final class NeuralNet implements CommonInterface {
    public static final int INPUTS=12, MAGIC=0x4e4e5133;
    public static final double SCALE=20.0;
    private int hidden;
    private double rate, momentum;
    private double[] w, velocity;
    public NeuralNet(int hidden,double rate,double momentum,long seed) {
        if(hidden<1 || rate<=0 || momentum<0 || momentum>=1) throw new IllegalArgumentException();
        this.hidden=hidden;this.rate=rate;this.momentum=momentum;
        w=new double[hidden*14+1];velocity=new double[w.length];
        Random rng=new Random(seed);double limit=Math.sqrt(6.0/(12+hidden));
        for(int i=0;i<hidden*13;i++) w[i]=(rng.nextDouble()*2-1)*limit;
        for(int j=0;j<hidden;j++) w[hidden*13+j]=(rng.nextDouble()*2-1)*Math.sqrt(6.0/(hidden+1));
    }
    public int hidden(){return hidden;}
    public double rate(){return rate;}
    public double momentum(){return momentum;}
    private double forward(double[] x,double[] z) {
        if(x.length!=INPUTS)throw new IllegalArgumentException("12 features required");
        double y=w[w.length-1];
        for(int j=0;j<hidden;j++) {
            double v=w[j*13+12];
            for(int i=0;i<12;i++)v+=w[j*13+i]*x[i];
            z[j]=Math.tanh(v);y+=w[hidden*13+j]*z[j];
        }
        return y;
    }
    public double output_for(double[] x){return SCALE*forward(x,new double[hidden]);}
    public double train(double[] x,double target) {
        if(!Double.isFinite(target))throw new IllegalArgumentException("Nonfinite target");
        double[] z=new double[hidden],dh=new double[hidden];
        double y=forward(x,z),error=target/SCALE-y;
        for(int j=0;j<hidden;j++)dh[j]=error*w[hidden*13+j]*(1-z[j]*z[j]);
        for(int j=0;j<hidden;j++) {
            for(int i=0;i<12;i++)step(j*13+i,dh[j]*x[i]);
            step(j*13+12,dh[j]);step(hidden*13+j,error*z[j]);
        }
        step(w.length-1,error);
        return 0.5*Math.pow(target-SCALE*y,2);
    }
    private void step(int i,double direction) {
        velocity[i]=momentum*velocity[i]+rate*direction;w[i]+=velocity[i];
        if(!Double.isFinite(w[i]))throw new IllegalStateException("Nonfinite weight");
    }
    public void resetMomentum(){Arrays.fill(velocity,0);}
    public double[] parameters(){return w.clone();}
    public void parameters(double[] p){if(p.length!=w.length)throw new IllegalArgumentException();w=p.clone();}
    public NeuralNet copy(){NeuralNet n=new NeuralNet(hidden,rate,momentum,0);n.w=w.clone();n.velocity=velocity.clone();return n;}
    private void write(OutputStream stream)throws IOException {
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(stream))) {
            out.writeInt(MAGIC);out.writeInt(INPUTS);out.writeInt(hidden);
            out.writeDouble(rate);out.writeDouble(momentum);out.writeDouble(SCALE);out.writeInt(w.length);
            for(double x:w)out.writeDouble(x);for(double x:velocity)out.writeDouble(x);
        }
    }
    public void save(String path)throws IOException{write(new RobocodeFileOutputStream(path));}
    public void saveOffline(String path)throws IOException{write(new FileOutputStream(path));}
    public void load(String path)throws IOException {
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(path)))) {
            if(in.readInt()!=MAGIC||in.readInt()!=INPUTS)throw new IOException("Wrong NN format");
            int h=in.readInt();double lr=in.readDouble(),mom=in.readDouble(),scale=in.readDouble();int size=in.readInt();
            if(h<1||h>1024||size!=h*14+1||lr<=0||!Double.isFinite(lr)||mom<0||mom>=1||!Double.isFinite(mom)||scale!=SCALE)throw new IOException("Invalid NN header");
            double[] p=new double[size],v=new double[size];
            for(int i=0;i<size;i++){p[i]=in.readDouble();if(!Double.isFinite(p[i]))throw new IOException("Invalid weight");}
            for(int i=0;i<size;i++){v[i]=in.readDouble();if(!Double.isFinite(v[i]))throw new IOException("Invalid momentum");}
            if(in.read()!=-1)throw new IOException("Trailing bytes");
            hidden=h;rate=lr;momentum=mom;w=p;velocity=v;
        }
    }
}
