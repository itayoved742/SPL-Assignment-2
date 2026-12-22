package memory;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SharedMatrixTest {

    @Test
    void constructorCopiesValues() {
        double[][] values = {{1, 2}, {3, 4}};
        SharedMatrix m = new SharedMatrix(values);
        values[0][0] = 100;
        assertEquals(2, m.length());
        assertEquals(2, m.cols());
        assertEquals(1.0, m.get(0).get(0));
        assertEquals(4.0, m.get(1).get(1));
    }

    @Test
    void constructorRejectsRowsOfDifferentLengths() {
        double[][] values = {{1, 2}, {3}};
        assertThrows(IllegalArgumentException.class, () -> new SharedMatrix(values));
    }

    @Test
    void viewSharesRows() {
        SharedMatrix m = new SharedMatrix(new double[][]{{1, 2}, {3, 4}, {5, 6}});
        SharedMatrix v = m.view(1, 3);
        assertEquals(2, v.length());
        assertEquals(3.0, v.get(0).get(0));
        v.get(0).set(1, 9);
        assertEquals(9.0, m.get(1).get(1));
    }

    @Test
    void readRowMajorReturnsCopy() {
        SharedMatrix m = new SharedMatrix(new double[][]{{1, 2}, {3, 4}});
        double[][] copy = m.readRowMajor();
        assertArrayEquals(new double[]{1, 2}, copy[0]);
        assertArrayEquals(new double[]{3, 4}, copy[1]);
        copy[0][0] = 100;
        assertEquals(1.0, m.get(0).get(0));
    }
}
