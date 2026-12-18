package spl.synapse.kernel;

import java.util.ArrayList;
import java.util.List;

public final class Partitioner {
    private Partitioner() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static int chunkSize(int units, int numThreads) {
        int twoN = 2 * numThreads;
        int c = (units + twoN - 1) / twoN;
        return Math.max(1, c);
    }

    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
        int c = chunkSize(units, numThreads);
        List<KernelTask> tasks = new ArrayList<>();
        int index = 0;
        for (int first = 0; first < units; first += c) {
            int last = Math.min(units, first + c) - 1;
            tasks.add(new KernelTask(index, first, last, body));
            index++;
        }
        return tasks;
    }
}
