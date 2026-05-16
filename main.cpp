#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cmath>
#include <set>

using namespace std;

vector<vector<double>> Matmul(const vector<vector <double>>& A,const vector<vector <double>>& B){
    vector<vector <double>> matrix;
    for(int i=0; i<A.size(); i++){
        vector<double> rows;
        for(int j=0; j<B[0].size(); j++){
            double sum = 0;
            for(int k=0; k<B.size(); k++){
                sum += A[i][k] * B[k][j];
            }
            rows.push_back(sum);
        }
        matrix.push_back(rows);
    }
    return matrix;
}

vector<vector <double>> Transpose(const vector<vector <double>>& matrix){
    int m = matrix.size();
    int n = matrix[0].size();
    vector<vector <double>> transposed(n,vector<double>(m, 0.0));
    for(int i=0; i<matrix.size(); i++){
        for(int j=0; j<matrix[0].size(); j++){
            transposed[j][i] = matrix[i][j];
        }
    }
    return transposed;
}

vector <double> Flatten(const vector<vector <double>>& matrix){
    vector<double> flat;
    
    for (const auto& row : matrix) {        
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

void printMatrix(const vector<vector<double>>& matrix) {
    for (int i = 0; i < matrix.size(); i++) {
        cout << "[ ";
        for (int j = 0; j < matrix[i].size(); j++) {
            cout << matrix[i][j] << " ";
        }
        cout << "]\n";
    }
}

vector<vector <double>> Matsub(const vector<vector <double>>& A, const vector<vector <double>>& B){
    vector<vector <double>> matsub(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<matsub.size(); i++){
        for(int j=0; j<matsub[0].size(); j++){
            matsub[i][j] = A[i][j] - B[i][j];
        }
    }
    return matsub;
}

vector<vector <double>> Matadd(const vector<vector <double>>& A, const vector<vector <double>>& B){
    vector<vector <double>> matadd(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<matadd.size(); i++){
        for(int j=0; j<matadd[0].size(); j++){
            matadd[i][j] = A[i][j] + B[i][j];
        }
    }
    return matadd;
}

vector<vector <double>> MatMulSca(const double s, const vector<vector <double>>& A){
    vector<vector <double>> mat_mul_sca(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<mat_mul_sca.size(); i++){
        for(int j=0; j<mat_mul_sca[0].size(); j++){
            mat_mul_sca[i][j] = A[i][j] * s;
        }
    }
    return mat_mul_sca;
}

vector<vector <double>> MataddSca(const double s, const vector<vector <double>>& A){
    vector<vector <double>> mat_add_sca(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<mat_add_sca.size(); i++){
        for(int j=0; j<mat_add_sca[0].size(); j++){
            mat_add_sca[i][j] = A[i][j] + s;
        }
    }
    return mat_add_sca;
}

vector<vector <double>> MatDivSca(const double s, const vector<vector <double>>& A){
    vector<vector <double>> mat_div_sca(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<mat_div_sca.size(); i++){
        for(int j=0; j<mat_div_sca[0].size(); j++){
            mat_div_sca[i][j] = A[i][j] / s;
        }
    }
    return mat_div_sca;
}


vector<vector <double>> Matsum(const vector <vector<double>>& A){
    vector<double> rows(A[0].size(), 0.0);
    for(int i=0; i<A.size(); i++){
        for(int j=0; j<A[0].size(); j++){
            rows[j] += A[i][j];
        }
    }
    return {rows};
}

static mt19937 global_rng(random_device{}());

void set_seed(int seed){
    global_rng.seed(static_cast<mt19937::result_type>(seed));
}

void initialize_parameters(vector<vector<double>>& weights, int n_features) {
        uniform_real_distribution<double> dist(-0.01, 0.01);
        weights.assign(n_features, vector<double>(1));
        for (int i = 0; i < n_features; ++i) {
            weights[i][0] = dist(global_rng);
        }
}

double clip(double epsilon, double data){
    if(data <= epsilon){
            return epsilon;
        } else if (data >= 1-epsilon){
            return 1-epsilon;
        }
        else{
            return data;
    }
}

vector<vector<double>> MatClip(const vector<vector<double>>& A) {
    vector<vector <double>> MatClipped(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<MatClipped.size(); i++){
        for(int j=0; j<MatClipped[0].size(); j++){
            MatClipped[i][j] = clip(1e-9, A[i][j]);
        }
    }
    return MatClipped;
}

vector<vector <double>> one_hot(const vector<double>& vec){
    set<int> sets(vec.begin(), vec.end());
    int K = sets.size();
    int m = vec.size();
    vector<vector <double>> result(m, vector(K, 0.0));
    for(int i=0; i<m; i++){
        result[i][vec[i]] = 1;
    }
    return result;   
}

vector<double> softmax(const vector<double>& row){
    vector<double> ezi;
    double sumezi = 0;
    for(int i=0; i<row.size(); i++){
            ezi.push_back(exp(row[i]));
            sumezi += exp(row[i]);
        }
    return MatDivSca(sumezi,{ezi})[0];
}

class LinearRegression{
    public:
    vector<vector<double>> weights;
    vector<vector<double>> bias;
    double learning_rate;
    int epochs;
    int n;

    LinearRegression(double lr = 0.01, int iter = 1000) {
        this->learning_rate = lr;
        this->epochs = iter;
    }

    virtual void fit(const vector <vector <double>>& X, const vector <vector <double>>& Y){
        this->n = X[0].size();
        initialize_parameters(this->weights, n);
        initialize_parameters(this->bias,1);
        for(int i=1; i<=this->epochs; i++){
            vector <vector<double>> y_hat = predict(X);
            if(i%100==0){
                cout <<"Epoch "<<i<<" loss: "<< setprecision(10) << this->lossCost(y_hat, Y) << "\n";
            }
            gradient_decent(X, y_hat, Y);
        }
    }

    virtual vector <vector<double>> predict(const vector<vector <double>>& X){
        double bias = this->bias[0][0];
        return MataddSca(bias, Matmul(X, this->weights));
    }

    void gradient_decent(const vector<vector <double>>& X, const vector<vector <double>>& y_hat, const vector<vector <double>>& y){
        vector <vector<double>> dw = MatMulSca(1.0 / (this->n), Matmul(Transpose(X), Matsub(y_hat, y)));
        vector<vector<double>> db = MatMulSca(1.0/(this->n), Matsum(Matsub(y_hat, y)));
        this->weights = Matsub(this->weights, MatMulSca(this->learning_rate, dw));
        this->bias = Matsub(this->bias, MatMulSca(this->learning_rate, db));
    }

    virtual double lossCost(const vector <vector <double>>& y_hat, const vector <vector <double>>& y){
        //using MAE
        vector <double>error = Flatten(Matsub(y_hat, y));        
        double squaredError = 0;
        for(int i=0; i<error.size(); i++){
            squaredError += error[i] * error[i];
        }
        double oneOver2n = 1.0 / (2.0 * this->n);
        return oneOver2n * squaredError;
    }
};

class LogisticRegression : public LinearRegression{
    public:
    using LinearRegression::LinearRegression;
    double sigmoid(double x){
        return 1.0 / (1 + exp(-x));
    }
    vector <vector<double>> predict(const vector<vector <double>>& X) override {
        double bias = this->bias[0][0];
        vector<vector<double>> predicts = MataddSca(bias, Matmul(X, this->weights));
        for(int i=0; i<predicts.size(); i++){
            for(int j=0; j<predicts[0].size(); j++){
                predicts[i][j] = sigmoid(predicts[i][j]);
            }   
        }
        return predicts;
    }

    double lossCost(const vector <vector <double>>& y_hat, const vector <vector <double>>& y){
        // Entropy Loss
        float epsilon = 1e-9;
        vector<vector<double>> y_hat_clipped = MatClip(y_hat);
        double error = 0;
           for(int i=0; i<y_hat_clipped.size(); i++){
            for(int j=0; j<y_hat_clipped[0].size(); j++){
                error += y[i][j] * log(y_hat_clipped[i][j]) + (1 - y[i][j]) * log(1 - y_hat_clipped[i][j]);
            }   
        }
        return -1.0/this->n * error;
    }
};

class SoftmaxRegression : public LinearRegression{
    public:
    using LinearRegression::LinearRegression;
    
    void fit(const vector <vector <double>>& X, const vector <vector <double>>& Y){
        vector <vector<double>> y_one_hot = one_hot(Flatten(Y));
        int K = y_one_hot[0].size();
        this->n = X[0].size();
        for(int i=0; i<this->n; i++){
            vector <vector <double>>row;
            initialize_parameters(row, K);
            this->weights.push_back(Flatten(row));
        }
        initialize_parameters(this->bias,K);
        this->bias = {Flatten(this->bias)};
        
        for(int i=1; i<=this->epochs; i++){
            vector <vector<double>> y_hat = predict(X);
            if(i%100==0){
                cout <<"Epoch "<<i<<" loss: "<< setprecision(10) << this->lossCost(y_hat, y_one_hot) << "\n";
            }
            gradient_decent(X, y_hat, y_one_hot);
        }
    }

    vector<vector<double>> probs(const vector<vector<double>>& preds){
        vector<vector<double>> results;
        for(int i=0; i<preds.size(); i++){
            results.push_back(softmax(preds[i]));
        }
        return results;
    }

    virtual vector <vector<double>> predict(const vector<vector <double>>& X){
        vector<vector <double>> matmul = Matmul(X, this->weights);
        vector<vector <double>> biasBroadcast(matmul.size(), this->bias[0]);
        return probs(Matadd(matmul, biasBroadcast));
    }

    double lossCost(const vector <vector <double>>& y_hat, const vector <vector <double>>& y){
        // Categorical Entropy Loss
        vector <vector <double>>yy_hat_log(y_hat.size(), vector<double>(y_hat[0].size(), 0.0));
           for(int i=0; i<yy_hat_log.size(); i++){
            for(int j=0; j<yy_hat_log[0].size(); j++){
                yy_hat_log[i][j] = log(y_hat[i][j]) * y[i][j];
            }   
        }
        double sum = 0;
        vector <vector<double>> error = Matsum(yy_hat_log);
        for(int i=0; i<y_hat[0].size(); i++){
            sum+=error[0][i];
        }
        return 1.0/this->n * (-sum);
    }
};

int main(){
    set_seed(97);
    vector<vector<double>> X = {
        // Class 0: Clear (Hot, Dry, Calm wind)
        {0.90, 0.20, 0.10},
        {0.85, 0.25, 0.15},
        {0.80, 0.30, 0.20},
        {0.95, 0.15, 0.05},

        // Class 1: Rainy (Cold, Very Humid, Strong wind)
        {0.20, 0.90, 0.85},
        {0.25, 0.85, 0.80},
        {0.15, 0.95, 0.90},
        {0.30, 0.80, 0.75},

        // Class 2: Cloudy (Cool, Slightly Humid, Moderate wind)
        {0.50, 0.60, 0.40},
        {0.45, 0.65, 0.45},
        {0.55, 0.55, 0.35},
        {0.40, 0.70, 0.50}
    };

    // Let your fit() function convert it to One-Hot later!
    vector<vector<double>> y = {
        {0}, {0}, {0}, {0}, // Clear
        {1}, {1}, {1}, {1}, // Rainy
        {2}, {2}, {2}, {2}  // Cloudy
    };

    // Initialize Softmax Model (Learning Rate 0.1, Epoch 2000)
    SoftmaxRegression model(0.1, 2000);
    model.fit(X, y);

    vector<vector<double>> X_test = {
        {0.88, 0.22, 0.12}, // Pattern similar to Clear -> Class 0 probability should be high
        {0.18, 0.92, 0.88}, // Pattern similar to Rainy -> Class 1 probability should be high
        {0.48, 0.62, 0.42}  // Pattern similar to Cloudy -> Class 2 probability should be high
    };

    cout << "Predictions for test data (probabilities for 3 classes):\n";
    vector<vector<double>> prediksi = model.predict(X_test);
    printMatrix(prediksi);

    cout << "\n\nweights" << endl;
    printMatrix(model.weights);
    cout << "biases" << endl;
    printMatrix(model.bias);
    return 0;
}