package scheduling;

import java.util.List;
import java.util.ArrayList;
import java.util.Random;

public class TiredExecutor {
    private final TiredThread[] workers;

    private final List<TiredThread> idle;

    private int pending;

    private Throwable failure;

    public TiredExecutor(int numThreads) {
        if (numThreads < 1) {
            throw new IllegalArgumentException("numThreads must be >= 1");
        }
        workers = new TiredThread[numThreads];
        idle = new ArrayList<>();
        pending = 0;
        Random random = new Random();
        for (int i = 0; i < numThreads; i++) {
            double factor = 0.5 + random.nextDouble();
            workers[i] = new TiredThread(i, factor, this);
            idle.add(workers[i]);
        }
        for (int i = 0; i < numThreads; i++) {
            workers[i].start();
        }
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        synchronized (this) {
            failure = null;
        }
        if (tasks == null) {
            throw new IllegalArgumentException("tasks cannot be null");
        }
        for (Runnable task : tasks) {
            if (task == null) {
                throw new IllegalArgumentException("task cannot be null");
            }
        }

        for (Runnable task : tasks) {
            TiredThread best;
            synchronized (this) {
                while (idle.isEmpty() && failure == null) {
                    wait();
                }
                if (failure != null) {
                    break;
                }

                best = idle.get(0);
                for (TiredThread w : idle) {
                    if (w.getFatigue() < best.getFatigue()
                            || (w.getFatigue() == best.getFatigue() && w.getWorkerId() < best.getWorkerId())) {
                        best = w;
                    }
                }

                idle.remove(best);
                pending++;
            }
            best.newTask(task);
        }

        synchronized (this) {
            while (pending > 0) {
                wait();
            }
            if (failure != null) {
                throw new TaskFailedException(failure);
            }
        }
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
        if (taskFailure != null && failure == null) {
            failure = taskFailure;
        }
        idle.add(worker);
        pending--;
        notifyAll();
    }

    public void shutdown() throws InterruptedException {
        for (TiredThread worker : workers) {
            worker.shutdown();
        }
        for (TiredThread worker : workers) {
            worker.join();
        }
    }

    public TiredThread[] getWorkers() {
        return workers;
    }
}
