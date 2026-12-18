package spl.synapse;

public enum Activation {
    RELU("relu"),
    SIGMOID("sigmoid"),
    SOFTMAX("softmax");

    private final String jsonName;

    Activation(String jsonName) {
        this.jsonName = jsonName;
    }

    public String jsonName() {
        return jsonName;
    }

    public static Activation fromName(String s) {
        for (Activation a : values()) {
            if (a.jsonName.equals(s)) {
                return a;
            }
        }
        return null;
    }

    public boolean isElementwise() {
        return this != SOFTMAX;
    }

    public double apply(double z) {
        switch (this) {
            case RELU:
                return Math.max(0.0, z);
            case SIGMOID:
                return 1.0 / (1.0 + StrictMath.exp(-z));
            default:
                throw new IllegalStateException("softmax is applied to a whole row, use softmaxRow");
        }
    }

    public double derivative(double z, double a) {
        switch (this) {
            case RELU:
                return z > 0 ? 1.0 : 0.0;
            case SIGMOID:
                return a * (1.0 - a);
            default:
                throw new IllegalStateException("softmax has no derivative here");
        }
    }

    public static void softmaxRow(double[] z, double[] out) {
        double m = z[0];
        for (int j = 1; j < z.length; j++) {
            if (z[j] > m) {
                m = z[j];
            }
        }

        double sum = 0.0;
        for (int j = 0; j < z.length; j++) {
            out[j] = StrictMath.exp(z[j] - m);
            sum += out[j];
        }

        for (int j = 0; j < z.length; j++) {
            out[j] = out[j] / sum;
        }
    }
}
