package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";
    private final BufferedWriter writer;
    private final StringBuilder stringBuilder = new StringBuilder();
    private boolean closed = false;

    public SchedulingLog(Path path) throws IOException {
        if (path == null) {
            throw new IllegalArgumentException("Path cannot be null");
        }
        if (path.getParent() != null) {
            Files.createDirectories(path.getParent());
        }
        writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8);
        stringBuilder.append(TASK_HEADER);
        stringBuilder.append("\n");
    }

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
        if (closed) {
            throw new IllegalStateException("Log is closed");
        }
        if (tasks == null || tasks.isEmpty()) {
            return;
        }
        if (kernel == null || target == null) {
            throw new IllegalArgumentException("Kernel and/or target cannot be null");
        }
        List<KernelTask> doneTasks = new ArrayList<>();
        for (KernelTask task : tasks) {
            if (task != null && task.hasRun()) {
                doneTasks.add(task);
            }
        }
        doneTasks.sort((t1, t2) -> Long.compare(t1.getIndex(), t2.getIndex())); // lambda :-0
        for (KernelTask task : doneTasks) {
            stringBuilder.append(batch).append(",")
                    .append(epoch).append(",")
                    .append(step).append(",")
                    .append(kernel.logName()).append(",")
                    .append(target).append(",")
                    .append(task.getIndex()).append(",")
                    .append(task.getWorkerId()).append(",")
                    .append(task.getFirst()).append(",")
                    .append(task.getLast()).append(",")
                    .append(task.getStartNs()).append(",")
                    .append(task.getEndNs()).append("\n");
        }
    }

    public void workers(TiredThread[] workers) {
        if (closed) {
            throw new IllegalStateException("Log is closed");
        }
        if (workers == null) {
            throw new IllegalArgumentException("Workers cannot be null");
        }
        TiredThread[] sortedWorkers = workers.clone();
        java.util.Arrays.sort(sortedWorkers, (w1, w2) -> Integer.compare(w1.getWorkerId(), w2.getWorkerId()));
        double totalFatigue = 0L;
        for (TiredThread worker : sortedWorkers) {
            totalFatigue = totalFatigue + worker.getFatigue();
        }
        double averageFatigue = totalFatigue / sortedWorkers.length;
        double totalFatigueDeviation = 0;
        for (TiredThread worker : sortedWorkers) {
            totalFatigueDeviation = totalFatigueDeviation + Math.pow(worker.getFatigue() - averageFatigue, 2);
        }
        stringBuilder.append("\n").append(WORKER_HEADER).append("\n");
        for (TiredThread worker : sortedWorkers) {
            stringBuilder.append(worker.getWorkerId()).append(",")
                    .append(NumberFormatter.format(worker.getFatigue())).append(",")
                    .append(worker.getTimeUsed()).append(",")
                    .append(worker.getTimeIdle()).append("\n");
        }
        stringBuilder
                .append("fairness,")
                .append(NumberFormatter.format(totalFatigueDeviation)).append("\n");
    }

    @Override
    public void close() throws IOException {
        if (closed) {
            return;
        } else {
            closed = true;
            try {
                writer.write(stringBuilder.toString());

            } finally {
                writer.close();
            }
        }
    }
}
