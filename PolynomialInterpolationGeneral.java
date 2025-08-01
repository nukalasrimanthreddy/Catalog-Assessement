import org.json.JSONObject;
import org.json.JSONTokener;

import java.io.FileInputStream;
import java.io.InputStream;
import java.math.BigInteger;
import java.util.*;

public class PolynomialInterpolationGeneral {

    public static void main(String[] args) {
        String inputFile = "input2.json";  // change path if needed or pass as argument
        
        try (InputStream is = new FileInputStream(inputFile)) {
            JSONObject json = new JSONObject(new JSONTokener(is));

            JSONObject keysObj = json.getJSONObject("keys");
            int n = keysObj.getInt("n");  // total points available (not strictly required)
            int k = keysObj.getInt("k");  // polynomial degree + 1, number of points to use

            // Map to hold all points sorted by x (integer)
            TreeMap<Integer, BigInteger> xyMap = new TreeMap<>();

            // Decode y-values using BigInteger (handles large numbers and custom bases)
            for (Object keyObj : json.keySet()) {
                String key = keyObj.toString();
                if ("keys".equals(key)) continue;

                JSONObject pointObj = json.getJSONObject(key);
                int base = Integer.parseInt(pointObj.getString("base"));
                String valueStr = pointObj.getString("value");

                BigInteger y = new BigInteger(valueStr, base);
                int x = Integer.parseInt(key);

                xyMap.put(x, y);
            }

            // Check for enough points
            if (xyMap.size() < k) {
                System.err.printf("Error: Input contains only %d points but k=%d are required.\n", xyMap.size(), k);
                return;
            }

            // Extract first k points
            List<Integer> xList = new ArrayList<>();
            List<Double> yList = new ArrayList<>();
            int count = 0;
            for (Map.Entry<Integer, BigInteger> entry : xyMap.entrySet()) {
                if (count++ == k) break;
                xList.add(entry.getKey());

                // Convert BigInteger to double (may lose precision if very large)
                double yDouble = entry.getValue().doubleValue();
                yList.add(yDouble);
            }

            // Build Vandermonde matrix and Y vector
            double[][] A = new double[k][k];
            double[] Y = new double[k];
            for (int i = 0; i < k; i++) {
                int x = xList.get(i);
                // Powers x^(k-1) down to x^0
                for (int j = 0; j < k; j++) {
                    A[i][j] = Math.pow(x, k - j -1);
                }
                Y[i] = yList.get(i);
            }

            // Solve linear system A*coeff = Y using Gaussian elimination
            double[] coeffs = gaussianElimination(A, Y);

            System.out.println("Constant term (c) = " + Math.round(coeffs[k -1]));

        } catch (Exception e) {
            System.err.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }

    /**
     * Gaussian elimination solver for linear system A*x = b
     * A is a square matrix (n x n)
     * b is vector (n)
     * Returns solution vector x
     */
    private static double[] gaussianElimination(double[][] A, double[] b) {
        int n = A.length;

        for (int pivot = 0; pivot < n; pivot++) {
            // Partial pivoting
            int maxRow = pivot;
            for (int r = pivot + 1; r < n; r++) {
                if (Math.abs(A[r][pivot]) > Math.abs(A[maxRow][pivot])) maxRow = r;
            }
            if (maxRow != pivot) {
                double[] tempRow = A[pivot];
                A[pivot] = A[maxRow];
                A[maxRow] = tempRow;

                double tempVal = b[pivot];
                b[pivot] = b[maxRow];
                b[maxRow] = tempVal;
            }

            if (Math.abs(A[pivot][pivot]) < 1e-14)
                throw new RuntimeException("Matrix singular or nearly singular at pivot " + pivot);

            // Eliminate below pivot
            for (int row = pivot + 1; row < n; row++) {
                double factor = A[row][pivot] / A[pivot][pivot];
                for (int col = pivot; col < n; col++)
                    A[row][col] -= factor * A[pivot][col];
                b[row] -= factor * b[pivot];
            }
        }
        double[] x = new double[n];
        for (int i = n-1; i >=0; i--) {
            double sum = b[i];
            for (int j = i+1; j < n; j++)
                sum -= A[i][j] * x[j];
            x[i] = sum / A[i][i];
        }

        return x;
    }
}
