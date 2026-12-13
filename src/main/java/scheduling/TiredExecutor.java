package scheduling;

import java.util.List;
import java.util.ArrayList;
import java.util.Random;

public class TiredExecutor {
    private final TiredThread[] workers;

    private final List<TiredThread> idle;

    private int pending;



    public TiredExecutor(int numThreads) {
        workers= new TiredThread[numThreads];
        idle=new ArrayList<>();
        pending=0;
         Random random = new Random();
        for (int i=0; i<numThreads; i++){
            double factor = 0.5 + random.nextDouble();
            workers[i]=new TiredThread(i,factor, this);
             idle.add(workers[i]);
        }
        for (int i = 0; i < numThreads; i++) {
            workers[i].start();
        }
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        for (Runnable task : tasks) {
            // 1. wait until there is an idle worker
            while (idle.isEmpty()) {
                wait();
            }

            // 2. choose the least tired idle worker
            TiredThread best = idle.get(0);
            for (TiredThread w : idle) {
                if (w.getFatigue() < best.getFatigue()
                        || (w.getFatigue() == best.getFatigue() && w.getWorkerId() < best.getWorkerId())) {
                    best = w;
                }
            }

            // 3. take him out of the idle list, count the task, give it to him
            idle.remove(best);
            pending++;
            best.newTask(task);
        }

        // 4. wait until all the tasks are finished (still missing)
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
        idle.add(worker);
        pending--;
        notifyAll();
    }

    public void shutdown() throws InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }

    public TiredThread[] getWorkers() {
        return workers;
    }
}
