package spl.synapse.kernel;

import spl.synapse.Activation;
import memory.SharedMatrix;
import memory.SharedVector;

public final class Kernels {
    public static final int BLOCK = 32;

    private Kernels() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange linear(SharedMatrix a, SharedMatrix w, SharedMatrix b, SharedMatrix z) {
        return (first, last) -> {
            int p = w.length();
            int d = w.cols();
            SharedVector bias = b.get(0);
            for (int i = first; i <= last; i++) {
                SharedVector aRow = a.get(i);
                SharedVector zRow = z.get(i);
                for (int j = 0; j < d; j++) {
                    double sum = 0.0;
                    for (int k = 0; k < p; k++) {
                        sum += aRow.get(k) * w.get(k).get(j);
                    }
                    sum += bias.get(j);
                    checkFinite(sum);
                    zRow.set(j, sum);
                }
            }
        };
    }

    public static UnitRange activate(SharedMatrix z, SharedMatrix a, Activation f, int[] argmax) {
        return (first, last) -> {
            for (int i = first; i <= last; i++) {
                SharedVector zRow = z.get(i);
                SharedVector aRow = a.get(i);
                int d = zRow.length();

                if (f.isElementwise()) {
                    for (int j = 0; j < d; j++) {
                        double value = f.apply(zRow.get(j));
                        checkFinite(value);
                        aRow.set(j, value);
                    }
                } else {
                    double[] out = new double[d];
                    Activation.softmaxRow(zRow.toArray(), out);
                    for (int j = 0; j < d; j++) {
                        checkFinite(out[j]);
                        aRow.set(j, out[j]);
                    }
                }

                if (argmax != null) {
                    int best = 0;
                    for (int j = 1; j < d; j++) {
                        if (aRow.get(j) > aRow.get(best)) {
                            best = j;
                        }
                    }
                    argmax[i] = best;
                }
            }
        };
    }

    public static UnitRange loss(SharedMatrix z, int[] labels, int offset, SharedMatrix losses) {
        return (first, last) -> {
            for (int i = first; i <= last; i++) {
                SharedVector zRow = z.get(i);
                int d = zRow.length();
                double m = zRow.get(0);
                for (int j = 1; j < d; j++) {
                    if (zRow.get(j) > m) {
                        m = zRow.get(j);
                    }
                }
                double s = 0.0;
                for (int j = 0; j < d; j++) {
                    s += StrictMath.exp(zRow.get(j) - m);
                }
                int y = labels[offset + i];
                double value = (m + StrictMath.log(s)) - zRow.get(y);
                checkFinite(value);
                losses.get(offset + i).set(0, value);
            }
        };
    }

    public static UnitRange outgrad(SharedMatrix p, int[] labels, int offset, SharedMatrix g) {
        return (first, last) -> {
            int b = p.length();
            for (int i = first; i <= last; i++) {
                SharedVector pRow = p.get(i);
                SharedVector gRow = g.get(i);
                int d = pRow.length();
                int y = labels[offset + i];
                for (int j = 0; j < d; j++) {
                    double target = (j == y) ? 1.0 : 0.0;
                    double value = (pRow.get(j) - target) / b;
                    checkFinite(value);
                    gRow.set(j, value);
                }
            }
        };
    }

    public static UnitRange wgrad(SharedMatrix aPrev, SharedMatrix g, SharedMatrix dW) {
        return (first, last) -> {
            int b = aPrev.length();
            int d = g.cols();
            for (int r = first; r <= last; r++) {
                SharedVector dWRow = dW.get(r);
                for (int j = 0; j < d; j++) {
                    double sum = 0.0;
                    for (int i = 0; i < b; i++) {
                        sum += aPrev.get(i).get(r) * g.get(i).get(j);
                    }
                    checkFinite(sum);
                    dWRow.set(j, sum);
                }
            }
        };
    }

   public static UnitRange bgradPartial(SharedMatrix g, SharedMatrix blocks) {
        return (first, last) -> {
            int b = g.length();
            int d = g.cols();
            for (int blk = first; blk <= last; blk++) {
                int start = blk * BLOCK;
                int end = Math.min(b, start + BLOCK);
                SharedVector blockRow = blocks.get(blk);
                for (int j = 0; j < d; j++) {
                    double sum = 0.0;
                    for (int i = start; i < end; i++) {
                        sum += g.get(i).get(j);
                    }
                    checkFinite(sum);
                    blockRow.set(j, sum);
                }
            }
        };
    }

    public static UnitRange bgradCombine(SharedMatrix blocks, SharedMatrix db) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange backprop(SharedMatrix g, SharedMatrix w, SharedMatrix zPrev, SharedMatrix aPrev,
                                     Activation fPrev, SharedMatrix gPrev) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange update(SharedMatrix w, SharedMatrix b, SharedMatrix dW, SharedMatrix db,
                                   double learningRate) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange lossPartial(SharedMatrix losses, SharedMatrix blocks) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static UnitRange lossCombine(SharedMatrix blocks, int numExamples, SharedMatrix epochLoss) {
        throw new UnsupportedOperationException("Not implemented");
    }

    private static void checkFinite(double value) {
        if (!Double.isFinite(value)) {
            throw new ArithmeticException("non-finite value");
        }
    }
}
