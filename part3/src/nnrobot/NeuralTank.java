package nnrobot;
import robocode.*;
import robocode.util.Utils;
import java.io.*;
import java.util.*;

/** Six 16-tick macro-actions; only one opponent is supported. */
public class NeuralTank extends AdvancedRobot {
    private static NeuralNet net;
    private static Replay replay;
    private static Random rng;
    private static Properties config;
    private double epsilon;
    private boolean intermediate, learning;
    private double gamma;
    private long backpropNanos;
    private double[] state;
    private int action, steps, wallHits, shots, hits;
    private long nextDecision;
    private double pending, totalReward, tdAbs, dealt, received;
    private double enemyX, enemyY, enemyEnergy=100, distance=500;
    private long lastScan=-100;
    private boolean finished;
    private static String cfg(String k, String fallback) {
        return config.getProperty(k,fallback);
    }
    public void run() {
        if (getRoundNum()==0 || net==null) {
            config = new Properties();
            try (InputStream in=new FileInputStream(getDataFile("config.properties"))) {
                config.load(in);
            } catch (IOException e) { out.println("Using default config: "+e); }
            long seed=Long.parseLong(cfg("seed","0"));
            rng = new Random(seed);
            net = new NeuralNet(Integer.parseInt(cfg("hidden","32")),
                    Double.parseDouble(cfg("rate","0.01")),Double.parseDouble(cfg("momentum","0.0")),seed);
            String initial=cfg("initial","initial.nn");
            if (!initial.equals("none")) {
                try { net.load(getDataFile(initial).getPath()); }
                catch(IOException e) { throw new IllegalStateException("Cannot load weights",e); }
                if (Boolean.parseBoolean(cfg("learning","true"))) net.resetMomentum();
            }
            replay=new Replay(Integer.parseInt(cfg("replay","1")),seed+7700);

        }
        if (getRoundNum()==0) out.println("CONFIG "+config);
        epsilon=Double.parseDouble(cfg("epsilon","0.1"));
        gamma=Double.parseDouble(cfg("gamma","0.95"));
        intermediate=Boolean.parseBoolean(cfg("intermediate","true"));
        learning=Boolean.parseBoolean(cfg("learning","true"));
        setAdjustGunForRobotTurn(true);
        setAdjustRadarForGunTurn(true);
        setAdjustRadarForRobotTurn(true);
        setTurnRadarRight(Double.POSITIVE_INFINITY);
        while (true) {
            if (lastScan>=0) {
                if (state==null || getTime()>=nextDecision) decide();
                aimAndFire();
            }
            if (getTime()-lastScan>4)
                setTurnRadarRight(Double.POSITIVE_INFINITY);
            execute();
        }
    }
    private double[] observe() {
        double d=Math.hypot(enemyX-getX(),enemyY-getY());
        double bearing=Utils.normalRelativeAngle(Math.atan2(enemyX-getX(),enemyY-getY())-getHeadingRadians());
        double wall=Math.min(Math.min(getX(),getBattleFieldWidth()-getX()),
                             Math.min(getY(),getBattleFieldHeight()-getY()));
        return Features.state(getEnergy(),enemyEnergy,d,bearing,wall,getBattleFieldWidth(),getBattleFieldHeight());
    }
    private int choose(double[] s) {
        if(rng.nextDouble()<epsilon)return rng.nextInt(6);
        double best=Double.NEGATIVE_INFINITY;int selected=0,ties=0;
        for(int a=0;a<6;a++) {
            double q=net.output_for(Features.input(s,a));
            if(q>best){best=q;selected=a;ties=1;}
            else if(q==best && rng.nextInt(++ties)==0)selected=a;
        }
        return selected;
    }
    private void decide() {
        double[] nextState=observe();
        if (state!=null) update(new Replay.Transition(state,action,pending,nextState,false));
        state=nextState; action=choose(nextState); pending=0;
        nextDecision=getTime()+16;
        // Reset old commands before issuing the selected macro-action.
        setAhead(0); setTurnRight(0);
        if (action==0) setAhead(120);
        if (action==1) setBack(120);
        if (action==2) { setAhead(120); setTurnLeft(45); }
        if (action==3) { setAhead(120); setTurnRight(45); }
        // Actions 4/5 stop and use a different bullet power.
    }
    private void update(Replay.Transition transition) {
        if (!learning) return;
        long start=System.nanoTime();double[] result=replay.learn(net,transition,gamma);
        backpropNanos+=System.nanoTime()-start;tdAbs+=result[0];steps+=(int)result[1];
    }
    private void aimAndFire() {
        double aim=Math.atan2(enemyX-getX(),enemyY-getY());
        setTurnGunRightRadians(Utils.normalRelativeAngle(aim-getGunHeadingRadians()));
        if (state!=null && getTime()-lastScan<=4 && getGunHeat()==0
                && Math.abs(Utils.normalRelativeAngle(aim-getGunHeadingRadians()))<0.12) {
            double power=action==4 ? 1 : action==5 ? 3 : 2;
            if (getEnergy()>power+0.1 && setFireBullet(power)!=null) shots++;
        }
    }
    public void onScannedRobot(ScannedRobotEvent e) {
        double abs=getHeadingRadians()+e.getBearingRadians();
        distance=e.getDistance();
        enemyX=getX()+Math.sin(abs)*distance;
        enemyY=getY()+Math.cos(abs)*distance;
        enemyEnergy=e.getEnergy(); lastScan=getTime();
        double turn=Utils.normalRelativeAngle(abs-getRadarHeadingRadians());
        setTurnRadarRightRadians(turn==0 ? 0.02 : 2*turn);
    }
    private void reward(double r) {
        if (state!=null && !finished) { pending+=r; totalReward+=r; }
    }
    public void onBulletHit(BulletHitEvent e) {
        double p=e.getBullet().getPower(), damage=4*p+Math.max(0,2*(p-1));
        dealt+=damage; hits++;
        if (intermediate) reward(damage/10.0);
    }
    public void onHitByBullet(HitByBulletEvent e) {
        double p=e.getBullet().getPower(), damage=4*p+Math.max(0,2*(p-1));
        received+=damage;
        if (intermediate) reward(-damage/10.0);
    }
    public void onHitWall(HitWallEvent e) {
        wallHits++; if (intermediate) reward(-0.2);
    }
    public void onWin(WinEvent e) { finish(1); }
    public void onDeath(DeathEvent e) { finish(0); }
    private void finish(int outcome) {
        if (finished) return;
        reward(outcome==1 ? 10 : outcome==0 ? -10 : 0);
        if (state!=null) update(new Replay.Transition(state,action,pending,null,true));
        finished=true;
        try {
            if (getRoundNum()==getNumRounds()-1)
                net.save(getDataFile("trained.nn").getPath());
            try (BufferedWriter writer=new BufferedWriter(new OutputStreamWriter(
                    new RobocodeFileOutputStream(getDataFile("metrics.csv").getPath(),getRoundNum()!=0),"UTF-8"))) {
                if(getRoundNum()==0)writer.write("round,outcome,reward,mean_abs_td,updates,shots,hits,dealt,received,wall_hits,ticks,backprop_ms\n");
                writer.write(String.format(Locale.US,"%d,%d,%.6f,%.6f,%d,%d,%d,%.3f,%.3f,%d,%d,%.6f%n",
                    getRoundNum()+1,outcome,totalReward,steps==0?0:tdAbs/steps,
                    steps,shots,hits,dealt,received,wallHits,getTime(),backpropNanos/1e6));
            }

        } catch(IOException e) { throw new IllegalStateException("Persistence failed",e); }
    }
}
