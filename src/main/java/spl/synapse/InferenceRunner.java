package spl.synapse;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Kernels;

import java.util.List;

public final class InferenceRunner {
    private InferenceRunner() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static String run(InputSpec spec, BatchRunner runner) throws SynapseException, InterruptedException {
        SharedMatrix a = new SharedMatrix(spec.getInputs());
        int rows = a.length();
        List<LayerSpec> layers = spec.getLayers();
        int[] argmax = new int[rows];

        for (int l = 0; l < layers.size(); l++) {
            LayerSpec layer = layers.get(l);
            SharedMatrix w = new SharedMatrix(layer.getWeights());
            SharedMatrix b = new SharedMatrix(layer.getBias());
            int d = layer.outputWidth();
            SharedMatrix z = new SharedMatrix(rows, d);
            SharedMatrix next = new SharedMatrix(rows, d);
            String target = "layers[" + l + "]";

            runner.run(KernelType.LINEAR, target, rows, Kernels.linear(a, w, b, z));

            int[] best = (l == layers.size() - 1) ? argmax : null;
            runner.run(KernelType.ACTIVATE, target, rows, Kernels.activate(z, next, layer.getActivation(), best));

            a = next;
        }

        return OutputWriter.inference(a, argmax);
    }
}
