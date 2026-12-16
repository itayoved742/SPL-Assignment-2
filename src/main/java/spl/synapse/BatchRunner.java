package spl.synapse;

import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.UnitRange;

public final class BatchRunner {

    final private TiredExecutor executor;
    final private SchedulingLog log;
    final private int numThreads;
    private int epoch=0;
    private int step=0;
    private int batch=0;

    public BatchRunner(TiredExecutor executor, int numThreads, SchedulingLog log) {
        if (executor == null || numThreads <= 0) {
            throw new IllegalArgumentException("Executor, log, or numThreads cannot be null or negative");
        }
        this.executor = executor;
        this.numThreads = numThreads;
        this.log = log;
    }

    public void setPosition(int epoch, int step) {
        if (epoch < 0 || step < 0) {
            throw new IllegalArgumentException("Epoch and step must be non-negative integers.");
        }
        this.epoch = epoch;
        this.step = step;
    }

    public void run(KernelType kernel, String target, int units, UnitRange body)
            throws SynapseException, InterruptedException {
        if (kernel == null || target == null || units <= 1 || body == null) {
            throw new IllegalArgumentException("Kernel, target, units, or body cannot be null or negative");
        }
    }
}
