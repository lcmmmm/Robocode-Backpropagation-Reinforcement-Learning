package nnrobot;
/** Continuous observations; no rounding, energy bins, distance bins or wall flag. */
public final class Features {
    private static double unit(double x){return 2*Math.max(0,Math.min(1,x))-1;}
    public static double[] state(double own,double enemy,double distance,double bearing,
                                 double wall,double width,double height) {
        return new double[]{unit(own/150),unit(enemy/150),unit(distance/Math.hypot(width,height)),
            Math.sin(bearing),Math.cos(bearing),unit(wall/(Math.min(width,height)/2))};
    }
    public static double[] input(double[] state,int action) {
        if(state.length!=6||action<0||action>=6)throw new IllegalArgumentException();
        double[] x=new double[12];System.arraycopy(state,0,x,0,6);x[6+action]=1;return x;
    }
    public static double[] lutInput(int own,int enemy,int distance,int bearing,int wall,int action){
        double[] energy={15,50,85},range={100,300,600};
        return input(state(energy[own],energy[enemy],range[distance],bearing*Math.PI/2,
                           wall==1?40:190,800,600),action);
    }
}
