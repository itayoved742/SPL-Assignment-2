package spl.synapse;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.SynapseException;
import java.util.ArrayList;
import java.util.List;
import parser.LayerSpec;
import parser.OutputWriter;
import spl.synapse.kernel.KernelType;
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
        List<SharedMatrix> epochLosses = new ArrayList<>(spec.getEpochs());
        int last = spec.numLayers() - 1;

        for (int epoch = 1; epoch <= spec.getEpochs(); epoch++) {
            int step = 1;
            for (int start = 0; start < spec.numExamples(); start += spec.getBatchSize()) {
                int b = Math.min(spec.getBatchSize(), spec.numExamples() - start);
                int bBlocks = (b + Kernels.BLOCK - 1) / Kernels.BLOCK;
                SharedMatrix batchInputs = inputs.view(start, start + b);
                runner.setPosition(epoch, step);

                for (int l = 0; l <= last; l++) {
                    LayerSpec layer = spec.getLayers().get(l);
                    String target = "layers[" + l + "]";
                    SharedMatrix layerInput;
                    if (l == 0) {
                        layerInput = batchInputs;
                    } else {
                        layerInput = a[l - 1].view(0, b);
                    }
                    SharedMatrix zCur = z[l].view(0, b);
                    SharedMatrix aCur = a[l].view(0, b);

                    runner.run(KernelType.LINEAR, target, b,
                            Kernels.linear(layerInput, weights.get(l), biases.get(l), zCur));
                    runner.run(KernelType.ACTIVATE, target, b,
                            Kernels.activate(zCur, aCur, layer.getActivation(), null));
                }

                runner.run(KernelType.LOSS, "loss", b,
                        Kernels.loss(z[last].view(0, b), spec.getLabels(), start, losses));
                runner.run(KernelType.OUTGRAD, "layers[" + last + "]", b,
                        Kernels.outgrad(a[last].view(0, b), spec.getLabels(), start, g[last].view(0, b)));

                for (int l = last; l >= 0; l--) {
                    String target = "layers[" + l + "]";
                    SharedMatrix gCur = g[l].view(0, b);
                    SharedMatrix bgradBlocksCur = bgradBlocks[l].view(0, bBlocks);
                    SharedMatrix aPrev;
                    if (l == 0) {
                        aPrev = batchInputs;
                    } else {
                        aPrev = a[l - 1].view(0, b);
                    }
                    int p = weights.get(l).length();
                    int d = weights.get(l).cols();

                    runner.run(KernelType.WGRAD, target, p,
                            Kernels.wgrad(aPrev, gCur, dW[l]));

                    runner.run(KernelType.BGRAD_PARTIAL, target, bBlocks,
                            Kernels.bgradPartial(gCur, bgradBlocksCur));

                    runner.run(KernelType.BGRAD_COMBINE, target, d,
                            Kernels.bgradCombine(bgradBlocksCur, db[l]));

                    if (l > 0) {
                        LayerSpec prevLayer = spec.getLayers().get(l - 1);
                        runner.run(KernelType.BACKPROP, target, b,
                                Kernels.backprop(gCur, weights.get(l), z[l - 1].view(0, b),
                                        aPrev, prevLayer.getActivation(), g[l - 1].view(0, b)));
                    }

                    runner.run(KernelType.UPDATE, target, p + 1,
                            Kernels.update(weights.get(l), biases.get(l), dW[l], db[l], spec.getLearningRate()));
                }

                step++;
            }

            runner.setPosition(epoch, 0);

            SharedMatrix currentLoss = new SharedMatrix(1, 1);

            runner.run(KernelType.LOSS_PARTIAL, "loss", lossBlocks.length(),
                    Kernels.lossPartial(losses, lossBlocks));

            runner.run(KernelType.LOSS_COMBINE, "loss", 1,
                    Kernels.lossCombine(lossBlocks, spec.numExamples(), currentLoss));

            epochLosses.add(currentLoss);
        }

        return OutputWriter.training(epochLosses, weights, biases);
    }
}
