package spl.synapse.kernel;

import memory.SharedMatrix;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class KernelsTest {

    @Test
    void wgradComputesTransposeTimesGradient() {
        SharedMatrix aPrev = new SharedMatrix(new double[][]{{1, 2}, {3, 4}});
        SharedMatrix g = new SharedMatrix(new double[][]{{1, 0, 2}, {0, 1, 1}});
        SharedMatrix dW = new SharedMatrix(2, 3);
        UnitRange body = Kernels.wgrad(aPrev, g, dW);
        body.compute(0, 1);
        assertArrayEquals(new double[]{1, 3, 5}, dW.get(0).toArray());
        assertArrayEquals(new double[]{2, 4, 8}, dW.get(1).toArray());
    }

    @Test
    void bgradPartialSumsEachBlockOf32Rows() {
        double[][] values = new double[34][];
        for (int i = 0; i < 34; i++) {
            values[i] = new double[]{1, 2};
        }
        SharedMatrix g = new SharedMatrix(values);
        SharedMatrix blocks = new SharedMatrix(2, 2);
        UnitRange body = Kernels.bgradPartial(g, blocks);
        body.compute(0, 1);
        assertArrayEquals(new double[]{32, 64}, blocks.get(0).toArray());
        assertArrayEquals(new double[]{2, 4}, blocks.get(1).toArray());
    }

    @Test
    void lossPartialSumsEachBlockOf32Losses() {
        SharedMatrix losses = new SharedMatrix(33, 1);
        for (int i = 0; i < 33; i++) {
            losses.get(i).set(0, 1.0);
        }
        SharedMatrix blocks = new SharedMatrix(2, 1);
        UnitRange body = Kernels.lossPartial(losses, blocks);
        body.compute(0, 1);
        assertEquals(32.0, blocks.get(0).get(0));
        assertEquals(1.0, blocks.get(1).get(0));
    }
}
