package spl.synapse;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.SynapseException;
import java.util.ArrayList;
import java.util.List;
import parser.LayerSpec;
import spl.synapse.kernel.Kernels;




public final class Trainer {

    private final InputSpec spec;
    private final BatchRunner runner;
    private final SharedMatrix inputs;
    private final List<SharedMatrix> weights;
    private final List<SharedMatrix> biases;
    private final SharedMatrix[] a;
    private final SharedMatrix[] z;
    private final SharedMatrix[] g;
    private final SharedMatrix[] dW;
    private final SharedMatrix[] db;
    private final SharedMatrix[] bgradBlocks;
    private final SharedMatrix losses;
    private final SharedMatrix lossBlocks;

    public Trainer(InputSpec spec, BatchRunner runner) {
        if (spec == null || runner == null) {
            throw new IllegalArgumentException("BatchRunner/InputSpec cannot be null");
        }
        this.spec = spec;
        this.runner = runner;

        int numLayers = spec.numLayers();
        int maxBatch = Math.min(spec.getBatchSize(), spec.numExamples());
        int maxBgradBlocks = (maxBatch + Kernels.BLOCK - 1) / Kernels.BLOCK;

        this.inputs = new SharedMatrix(spec.getInputs());
        this.weights = new ArrayList<>();
        this.biases = new ArrayList<>();
        this.a = new SharedMatrix[numLayers];
        this.z = new SharedMatrix[numLayers];
        this.g = new SharedMatrix[numLayers];
        this.dW = new SharedMatrix[numLayers];
        this.db = new SharedMatrix[numLayers];
        this.bgradBlocks = new SharedMatrix[numLayers];

        for (int i = 0; i < numLayers; i++) {
            LayerSpec layer = spec.getLayers().get(i);
            int inW = layer.inputWidth();
            int outW = layer.outputWidth();

            weights.add(new SharedMatrix(layer.getWeights()));
            biases.add(new SharedMatrix(layer.getBias()));
            a[i] = new SharedMatrix(maxBatch, outW);
            z[i] = new SharedMatrix(maxBatch, outW);
            g[i] = new SharedMatrix(maxBatch, outW);
            dW[i] = new SharedMatrix(inW, outW);
            db[i] = new SharedMatrix(1, outW);
            bgradBlocks[i] = new SharedMatrix(maxBgradBlocks, outW);
        }

        this.losses = new SharedMatrix(spec.numExamples(), 1);
        this.lossBlocks = new SharedMatrix((spec.numExamples() + Kernels.BLOCK - 1) / Kernels.BLOCK, 1);
    }


    public String run() throws SynapseException, InterruptedException {
        throw new UnsupportedOperationException("Not implemented");
    }
}
