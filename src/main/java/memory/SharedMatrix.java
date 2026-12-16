package memory;

import java.util.Arrays;
import java.util.Comparator;

public class SharedMatrix {
    private final SharedVector[] vectors;

    public SharedMatrix(int rows, int cols) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("Rows and columns must be non negative integers.");
        }
         vectors = new SharedVector[rows];
         for (int i = 0; i < rows; i++) {
             vectors[i] = new SharedVector(cols);
         }
       
    }

    public SharedMatrix(double[][] matrix) {
        if (matrix == null) {
            throw new IllegalArgumentException("Matrix cannot be null.");
        }
        else{
            vectors = new SharedVector[matrix.length];
            for (int i = 0; i < matrix.length; i++) {
                if (matrix[i] == null) {
                    throw new IllegalArgumentException("Matrix rows cannot be null.");  
                }
                if (matrix[i].length != matrix[0].length) {
                    throw new IllegalArgumentException("All rows must have the same number of columns.");
                }
                else{
                    vectors[i] = new SharedVector(matrix[i]);
                }
        }
    }
    }

    public SharedMatrix(SharedVector[] rows) {
        if (rows == null) {
            throw new IllegalArgumentException("Rows cannot be null.");
        }
        vectors = new SharedVector[rows.length];
        for (int i = 0; i < rows.length; i++) {
            if (rows[i] == null) {
                throw new IllegalArgumentException("Row vectors cannot be null."); 
            }
            if (i > 0 && rows[i].length() != rows[0].length()) {
                throw new IllegalArgumentException("All row vectors must have the same length.");
            }
            vectors[i] = rows[i];
        }
    }

    public SharedVector get(int index) {
        if (index < 0 || index >= vectors.length) {
            throw new IndexOutOfBoundsException("Index out of bounds: " + index);
        }
        return vectors[index];
    }

    public int length() {
        return vectors.length;
    }

    public int cols() {
        if (vectors.length == 0) {
            return 0;
        }
        return vectors[0].length();
    }

    public SharedMatrix view(int from, int to) {
        if (from < 0 || to > vectors.length || from > to) {
            throw new IndexOutOfBoundsException("Invalid view range: from=" + from + ", to=" + to);
        }

        SharedMatrix ans = new SharedMatrix(Arrays.copyOfRange(vectors, from, to));
        return ans;
    }

    public double[][] readRowMajor() {
    SharedVector[] sortedVectors = vectors.clone();
    Arrays.sort(sortedVectors, Comparator.comparingLong(SharedVector::getId));

    int lockedVectorsCount = 0;
    try {
        for (SharedVector vector : sortedVectors) {
            vector.readLock();
            lockedVectorsCount++;
        }

        double[][] result = new double[vectors.length][];
        for (int i = 0; i < vectors.length; i++) {
            result[i] = vectors[i].toArray();
        }
        return result;
    } finally {
        for (int i = lockedVectorsCount - 1; i >= 0; i--) {
            sortedVectors[i].readUnlock();
        }
    }
}
        
        
    }

