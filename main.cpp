#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cmath>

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
    cout << "------------------\n";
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

double Matsum(vector<double> A){
    double results = 0;
    for(int i=0; i<A.size(); i++){
        results+=A[i];
    }
    return results;
}

void initialize_weights_random(vector<vector<double>>& weights, int n_features) {
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<double> dist(-0.01, 0.01);

        weights.assign(n_features, vector<double>(1));

        for (int i = 0; i < n_features; ++i) {
            weights[i][0] = dist(gen);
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

class LinearRegression{
    public:
    vector<vector<double>> weights;
    double bias;
    double learning_rate;
    int epochs;
    int n;
 
    LinearRegression(double lr = 0.01, int iter = 1000) {
        this->learning_rate = lr;
        this->epochs = iter;
    }

    void fit(const vector <vector <double>>& X, const vector <vector <double>>& Y){
        this->n = X[0].size();
        initialize_weights_random(this->weights, n);
        this->bias = 0;
        for(int i=0; i<this->epochs; i++){
            vector <vector<double>> y_hat = predict(X);
            if(i%100==0){
                cout <<"Epoch "<<i<<" loss: "<< setprecision(10) << this->lossCost(y_hat, Y) << "\n";
            }
            gradient_decent(X, y_hat, Y);
        }
    }

    virtual vector <vector<double>> predict(const vector<vector <double>>& X){
        return MataddSca(this->bias, Matmul(X, this->weights));
    }

    void gradient_decent(const vector<vector <double>>& X, const vector<vector <double>>& y_hat, const vector<vector <double>>& y){
        vector <vector<double>> dw = MatMulSca(1.0 / (this->n), Matmul(Transpose(X), Matsub(y_hat, y)));
        double db = Matsum(Flatten(Matsub(y_hat, y)));
        this->weights = Matsub(this->weights, MatMulSca(this->learning_rate, dw));
        this->bias = this->bias - this->learning_rate*db;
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
        vector<vector<double>> predicts = MataddSca( this->bias, Matmul(X, this->weights));
        for(int i=0; i<predicts.size(); i++){
            for(int j=0; j<predicts[0].size(); j++){
                predicts[i][j] = sigmoid(predicts[i][j]);
            }   
        }
        return predicts;
    }

    double lossCost(const vector <vector <double>>& y_hat, const vector <vector <double>>& y){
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


int main(){
    std::cout << "=== UJICOBA LINEAR REGRESSION (Harga Rumah) ===\n\n";

    // Data Training
    std::vector<std::vector<double>> X = {
        {50.0, 2.0},   // Rumah kecil, 2 kamar
        {100.0, 3.0},  // Rumah sedang, 3 kamar
        {45.0, 1.0},   // Rumah mungil, 1 kamar
        {120.0, 4.0},  // Rumah besar, 4 kamar
        {80.0, 3.0}    // Rumah lumayan, 3 kamar
    };

    std::vector<std::vector<double>> y = {
        {5.0},   // 500 Juta
        {12.0},  // 1.2 Miliar
        {4.0},   // 400 Juta
        {15.0},  // 1.5 Miliar
        {9.0}    // 900 Juta
    };

    // Data Testing: Coba tebak rumah dengan luas 90m2 dan 3 kamar!
    std::vector<std::vector<double>> X_test = {
        {90.0, 3.0} 
    };
    
    // (Panggil model Linear di sini)
    LinearRegression model(0.0001, 1500);

    model.fit(X, y);

    cout<<"Prediksi data Test"<<endl;
    vector<vector<double>> prediksi = model.predict(X_test);
    printMatrix(prediksi);

    cout<<"\n\nweigts"<<endl;
    printMatrix(model.weights);
    cout<<"biases"<<endl;
    cout<<model.bias<<endl;

    return 0;
}