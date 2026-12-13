package parser;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ValidatorTest {

    // A temporary folder that JUnit creates for every test and deletes afterwards.
    @TempDir
    Path dir;

    // The two layers and the inputs of the example in the assignment (section 6.1).
    // Single quotes are used here to keep the text readable; write() turns them into double quotes.
    private static final String LAYER0 =
            "{'weights': [[0.5, -0.5, 1.0], [0.5, 0.5, -1.0]], 'bias': [[0, 0, 0.5]], 'activation': 'relu'}";
    private static final String LAYER1 =
            "{'weights': [[1, -1], [-1, 1], [0.5, 0.5]], 'bias': [[0, 0]], 'activation': 'softmax'}";
    private static final String INPUTS = "'inputs': [[0, 0], [0, 1], [1, 0], [1, 1]]";
    private static final String TRAIN_FIELDS =
            "'labels': [0, 1, 1, 0], 'learningRate': 0.1, 'epochs': 3, 'batchSize': 3";

    // ===== Helpers =====

    private static String infer(String layers) {
        return "{'mode': 'infer', 'layers': [" + layers + "], " + INPUTS + "}";
    }

    private static String train(String layers, String trainFields) {
        return "{'mode': 'train', 'layers': [" + layers + "], " + INPUTS + ", " + trainFields + "}";
    }

    private Path write(String json) throws IOException {
        Path file = dir.resolve("input.json");
        Files.write(file, json.replace('\'', '"').getBytes(StandardCharsets.UTF_8));
        return file;
    }

    private void expectError(String json, String code, String at, String message) throws IOException {
        Path file = write(json);
        SynapseException e = assertThrows(SynapseException.class, () -> Validator.validate(file));
        assertEquals(code, e.getCode());
        assertEquals(at, e.getAt());
        assertEquals(message, e.getMessage());
    }

    // ===== Valid inputs =====

    @Test
    void validInferenceInput() throws Exception {
        InputSpec spec = Validator.validate(write(infer(LAYER0 + ", " + LAYER1)));
        assertEquals(Mode.INFER, spec.getMode());
        assertEquals(2, spec.numLayers());
        assertEquals(4, spec.numExamples());
        assertEquals(2, spec.outputWidth());
    }

    @Test
    void validTrainingInput() throws Exception {
        InputSpec spec = Validator.validate(write(train(LAYER0 + ", " + LAYER1, TRAIN_FIELDS)));
        assertEquals(Mode.TRAIN, spec.getMode());
        assertArrayEquals(new int[]{0, 1, 1, 0}, spec.getLabels());
        assertEquals(0.1, spec.getLearningRate());
        assertEquals(3, spec.getEpochs());
        assertEquals(3, spec.getBatchSize());
    }

    // ===== E1: malformed input =====

    @Test
    void e1NotJson() throws Exception {
        expectError("{ this is not json", "E1", "", "malformed input");
    }

    @Test
    void e1FileDoesNotExist() {
        Path missing = dir.resolve("no-such-file.json");
        SynapseException e = assertThrows(SynapseException.class, () -> Validator.validate(missing));
        assertEquals("E1", e.getCode());
    }

    @Test
    void e1TopLevelIsNotAnObject() throws Exception {
        expectError("[1, 2, 3]", "E1", "", "malformed input");
    }

    @Test
    void e1MissingMode() throws Exception {
        expectError("{'layers': [" + LAYER0 + "], " + INPUTS + "}", "E1", "", "malformed input");
    }

    @Test
    void e1UnknownMode() throws Exception {
        expectError(infer(LAYER0 + ", " + LAYER1).replace("infer", "predict"), "E1", "", "malformed input");
    }

    @Test
    void e1EmptyLayers() throws Exception {
        expectError(infer(""), "E1", "", "malformed input");
    }

    @Test
    void e1LayerWithoutBias() throws Exception {
        String layer = "{'weights': [[1, 2], [3, 4]], 'activation': 'relu'}";
        expectError(infer(layer), "E1", "", "malformed input");
    }

    @Test
    void e1MissingInputs() throws Exception {
        expectError("{'mode': 'infer', 'layers': [" + LAYER0 + "]}", "E1", "", "malformed input");
    }

    @Test
    void e1TrainingWithoutEpochs() throws Exception {
        String fields = "'labels': [0, 1, 1, 0], 'learningRate': 0.1, 'batchSize': 3";
        expectError(train(LAYER0 + ", " + LAYER1, fields), "E1", "", "malformed input");
    }

    // ===== E2: unknown activation =====

    @Test
    void e2UnknownActivation() throws Exception {
        String layer0 = LAYER0.replace("relu", "gelu");
        expectError(infer(layer0 + ", " + LAYER1), "E2", "layers[0].activation", "unknown activation 'gelu'");
    }

    // ===== E3: bad hyper-parameter =====

    @Test
    void e3LearningRateZero() throws Exception {
        String fields = TRAIN_FIELDS.replace("0.1", "0");
        expectError(train(LAYER0 + ", " + LAYER1, fields), "E3", "learningRate", "bad hyper-parameter 'learningRate'");
    }

    @Test
    void e3EpochsNotWhole() throws Exception {
        String fields = TRAIN_FIELDS.replace("'epochs': 3", "'epochs': 2.5");
        expectError(train(LAYER0 + ", " + LAYER1, fields), "E3", "epochs", "bad hyper-parameter 'epochs'");
    }

    @Test
    void e3BatchSizeZero() throws Exception {
        String fields = TRAIN_FIELDS.replace("'batchSize': 3", "'batchSize': 0");
        expectError(train(LAYER0 + ", " + LAYER1, fields), "E3", "batchSize", "bad hyper-parameter 'batchSize'");
    }

    // ===== E4: labels =====

    @Test
    void e4TooFewLabels() throws Exception {
        String fields = TRAIN_FIELDS.replace("[0, 1, 1, 0]", "[0, 1, 1]");
        expectError(train(LAYER0 + ", " + LAYER1, fields), "E4", "labels", "labels do not match inputs");
    }

    @Test
    void e4LabelOutOfRange() throws Exception {
        // The example from section 6.2 of the assignment.
        String fields = TRAIN_FIELDS.replace("[0, 1, 1, 0]", "[0, 1, 2, 0]");
        expectError(train(LAYER0 + ", " + LAYER1, fields), "E4", "labels[2]", "bad label");
    }

    // ===== E5: softmax =====

    @Test
    void e5SoftmaxBeforeLastLayer() throws Exception {
        // The example from section 6.2 of the assignment.
        String layer0 = LAYER0.replace("relu", "softmax");
        expectError(train(layer0 + ", " + LAYER1, TRAIN_FIELDS),
                "E5", "layers[0].activation", "softmax must be the last activation");
    }

    @Test
    void e5TrainingWithoutSoftmaxOutput() throws Exception {
        String layer1 = LAYER1.replace("softmax", "sigmoid");
        expectError(train(LAYER0 + ", " + layer1, TRAIN_FIELDS),
                "E5", "layers[1].activation", "train requires a softmax output");
    }

    // ===== E6: invalid matrix =====

    @Test
    void e6InputsNotAMatrix() throws Exception {
        String json = infer(LAYER0 + ", " + LAYER1).replace("[[0, 0], [0, 1], [1, 0], [1, 1]]", "[1, 2]");
        expectError(json, "E6", "inputs", "invalid matrix");
    }

    @Test
    void e6WeightsRowsOfDifferentLength() throws Exception {
        String layer1 = LAYER1.replace("[0.5, 0.5]", "[0.5]");
        expectError(infer(LAYER0 + ", " + layer1), "E6", "layers[1].weights", "invalid matrix");
    }

    @Test
    void e6BiasContainsText() throws Exception {
        String layer0 = LAYER0.replace("[[0, 0, 0.5]]", "[[0, 'x', 0.5]]");
        expectError(infer(layer0 + ", " + LAYER1), "E6", "layers[0].bias", "invalid matrix");
    }

    // ===== E7: dimension mismatch =====

    @Test
    void e7WeightsDoNotFitPreviousWidth() throws Exception {
        String layer1 = LAYER1.replace("[[1, -1], [-1, 1], [0.5, 0.5]]", "[[1, -1], [-1, 1]]");
        expectError(infer(LAYER0 + ", " + layer1),
                "E7", "layers[1].weights", "dimension mismatch: expected 3 rows, got 2");
    }

    @Test
    void e7BiasWrongWidth() throws Exception {
        // The example from section 6.2 of the assignment.
        String layer1 = LAYER1.replace("[[0, 0]]", "[[0, 0, 0]]");
        expectError(train(LAYER0 + ", " + layer1, TRAIN_FIELDS),
                "E7", "layers[1].bias", "dimension mismatch: expected (1x2), got (1x3)");
    }

    // ===== Order of the checks =====

    @Test
    void firstErrorInOrderIsReported() throws Exception {
        // The example from section 6.2: layer 0 is checked before layer 1.
        String layer0 = LAYER0.replace("relu", "gelu");
        String layer1 = LAYER1.replace("[[0, 0]]", "[[0]]");
        expectError(train(layer0 + ", " + layer1, TRAIN_FIELDS),
                "E2", "layers[0].activation", "unknown activation 'gelu'");
    }
}
