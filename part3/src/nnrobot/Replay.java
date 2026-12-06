package nnrobot;
import java.util.*;
/** The most recent n transitions; one shuffled pass per decision. */
public final class Replay {
    public static final class Transition {
        final double[] state,next;final int action;final double reward;final boolean terminal;
        public Transition(double[] s,int a,double r,double[] next,boolean terminal){
            state=s.clone();action=a;reward=r;this.next=next==null?null:next.clone();this.terminal=terminal;
        }
    }
    private final int capacity;
    private final ArrayDeque<Transition> memory=new ArrayDeque<>();
    private final Random rng;
    public Replay(int capacity,long seed){if(capacity<1)throw new IllegalArgumentException();this.capacity=capacity;rng=new Random(seed);}
    public int size(){return memory.size();}
    public static double max(NeuralNet net,double[] state){
        double best=Double.NEGATIVE_INFINITY;
        for(int a=0;a<6;a++)best=Math.max(best,net.output_for(Features.input(state,a)));return best;
    }
    public static double target(NeuralNet net,Transition t,double gamma){return t.reward+(t.terminal?0:gamma*max(net,t.next));}
    public double[] learn(NeuralNet net,Transition transition,double gamma){
        memory.addLast(transition);if(memory.size()>capacity)memory.removeFirst();
        List<Transition> order=new ArrayList<>(memory);Collections.shuffle(order,rng);
        double absolute=0;
        for(Transition t:order){
            double[] x=Features.input(t.state,t.action);double old=net.output_for(x);
            double delta=target(net,t,gamma)-old;
            net.train(x,old+0.1*delta);absolute+=Math.abs(delta);
        }
        return new double[]{absolute,order.size()};
    }
}
