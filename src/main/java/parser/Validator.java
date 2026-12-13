package parser;

import com.fasterxml.jackson.databind.JsonNode;
import spl.synapse.Activation;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public final class Validator {
    private Validator() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        // ===== Group 1: structure (E1) =====
        JsonNode root = new InputParser().parse(inputFile.toString());
        if (!root.isObject()) {
            throw SynapseException.malformed();
        }

        JsonNode modeNode = root.get("mode");
        if (modeNode == null || !modeNode.isTextual()) {
            throw SynapseException.malformed();
        }
        Mode mode = Mode.fromJson(modeNode.asText());
        if (mode == null) {
            throw SynapseException.malformed();
        }

        JsonNode layersNode = root.get("layers");
        if (layersNode == null || !layersNode.isArray() || layersNode.size() == 0) {
            throw SynapseException.malformed();
        }
        for (int i = 0; i < layersNode.size(); i++) {
            JsonNode layer = layersNode.get(i);
            if (!layer.isObject()
                    || !layer.has("weights")
                    || !layer.has("bias")
                    || layer.get("activation") == null
                    || !layer.get("activation").isTextual()) {
                throw SynapseException.malformed();
            }
        }

        if (!root.has("inputs")) {
            throw SynapseException.malformed();
        }

        if (mode == Mode.TRAIN) {
            if (!root.has("labels") || !root.has("learningRate")
                    || !root.has("epochs") || !root.has("batchSize")) {
                throw SynapseException.malformed();
            }
        }

        // ===== Group 2: inputs is a matrix (E6) =====
        double[][] inputs = readMatrix(root.get("inputs"), "inputs");

        // ===== Group 3: every layer, in order (E6, E2, E5, E7) =====
        List<LayerSpec> layers = new ArrayList<>();
        int prevWidth = inputs[0].length;
        int lastLayer = layersNode.size() - 1;
        for (int i = 0; i < layersNode.size(); i++) {
            JsonNode layer = layersNode.get(i);

            double[][] weights = readMatrix(layer.get("weights"), SynapseException.layerField(i, "weights"));
            double[][] bias = readMatrix(layer.get("bias"), SynapseException.layerField(i, "bias"));

            String name = layer.get("activation").asText();
            Activation activation = Activation.fromName(name);
            if (activation == null) {
                throw SynapseException.unknownActivation(i, name);
            }
            if (activation == Activation.SOFTMAX && i != lastLayer) {
                throw SynapseException.softmaxNotLast(i);
            }

            if (weights.length != prevWidth) {
                throw SynapseException.rowsMismatch(i, prevWidth, weights.length);
            }
            int width = weights[0].length;
            if (bias.length != 1 || bias[0].length != width) {
                throw SynapseException.biasMismatch(i, width, bias.length, bias[0].length);
            }

            layers.add(new LayerSpec(weights, bias, activation));
            prevWidth = width;
        }

        if (mode == Mode.INFER) {
            return InputSpec.forInference(layers, inputs);
        }

        // ===== Group 4: training only (E5, E3, E4) =====
        if (layers.get(lastLayer).getActivation() != Activation.SOFTMAX) {
            throw SynapseException.trainRequiresSoftmax(lastLayer);
        }

        JsonNode rateNode = root.get("learningRate");
        if (!rateNode.isNumber() || !Double.isFinite(rateNode.doubleValue()) || rateNode.doubleValue() <= 0) {
            throw SynapseException.badHyperParameter("learningRate");
        }
        double learningRate = rateNode.doubleValue();
        int epochs = readPositiveInt(root.get("epochs"), "epochs");
        int batchSize = readPositiveInt(root.get("batchSize"), "batchSize");

        JsonNode labelsNode = root.get("labels");
        if (!labelsNode.isArray() || labelsNode.size() != inputs.length) {
            throw SynapseException.labelsMismatch();
        }
        int classes = prevWidth;
        int[] labels = new int[labelsNode.size()];
        for (int i = 0; i < labelsNode.size(); i++) {
            JsonNode label = labelsNode.get(i);
            if (!label.isIntegralNumber() || !label.canConvertToInt()
                    || label.intValue() < 0 || label.intValue() >= classes) {
                throw SynapseException.badLabel(i);
            }
            labels[i] = label.intValue();
        }

        return InputSpec.forTraining(layers, inputs, labels, learningRate, epochs, batchSize);
    }

    // Checks that node is a matrix and copies it into a double[][] (E6 at "at" if not).
    private static double[][] readMatrix(JsonNode node, String at) throws SynapseException {
        if (!node.isArray() || node.size() == 0) {
            throw SynapseException.invalidMatrix(at);
        }
        int rows = node.size();
        int cols = node.get(0).size();
        double[][] matrix = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            JsonNode row = node.get(r);
            if (!row.isArray() || row.size() == 0 || row.size() != cols) {
                throw SynapseException.invalidMatrix(at);
            }
            for (int c = 0; c < cols; c++) {
                JsonNode value = row.get(c);
                if (!value.isNumber()) {
                    throw SynapseException.invalidMatrix(at);
                }
                matrix[r][c] = value.doubleValue();
            }
        }
        return matrix;
    }

    // Checks that node is a whole number >= 1 (E3 at "field" if not).
    private static int readPositiveInt(JsonNode node, String field) throws SynapseException {
        if (!node.isIntegralNumber() || !node.canConvertToInt() || node.intValue() < 1) {
            throw SynapseException.badHyperParameter(field);
        }
        return node.intValue();
    }
}
