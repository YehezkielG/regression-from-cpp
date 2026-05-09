#include <iostream>
#include <vector>
#include <random>
#include <iomanip>

using namespace std;

vector<vector<double>> Matmul(vector<vector <double>> A, vector<vector <double>> B){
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

vector<vector <double>> Transpose(vector<vector <double>> matrix){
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

vector <double> Flatten(vector<vector <double>> matrix){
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

vector<vector <double>> Matsub(vector<vector <double>> A, vector<vector <double>> B){
    vector<vector <double>> matsub(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<matsub.size(); i++){
        for(int j=0; j<matsub[0].size(); j++){
            matsub[i][j] = A[i][j] - B[i][j];
        }
    }
    return matsub;
}

vector<vector <double>> Matadd(vector<vector <double>> A, vector<vector <double>> B){
    vector<vector <double>> matadd(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<matadd.size(); i++){
        for(int j=0; j<matadd[0].size(); j++){
            matadd[i][j] = A[i][j] + B[i][j];
        }
    }
    return matadd;
}

vector<vector <double>> MatMulSca(double s, vector<vector <double>> A){
    vector<vector <double>> mat_mul_sca(A.size(), vector(A[0].size(), 0.0));
    for(int i=0; i<mat_mul_sca.size(); i++){
        for(int j=0; j<mat_mul_sca[0].size(); j++){
            mat_mul_sca[i][j] = A[i][j] * s;
        }
    }
    return mat_mul_sca;
}

double Matsum(vector<double> A){
    double results = 0;
    for(int i=0; i<A.size(); i++){
        results+=A[i];
    }
    return results;
}

class LinearRegression{
    public:
    vector<vector<double>> weights;
    double biases;
    double learning_rate;
    int epochs;
    int n;

    void initialize_weights_random(vector<vector<double>>& weights, int n_features) {
        random_device rd;
        mt19937 gen(rd());
        uniform_real_distribution<double> dist(-0.01, 0.01);

        weights.assign(n_features, vector<double>(1));

        for (int i = 0; i < n_features; ++i) {
            weights[i][0] = dist(gen);
        }
    }

    LinearRegression(double lr = 0.01, int iter = 1000) {
        this->learning_rate = lr;
        this->epochs = iter;
    }

    void fit(vector <vector <double>> X, vector <vector <double>> Y){
        this->n = X[0].size();
        this->initialize_weights_random(this->weights, n);
        this->biases = 0;
        for(int i=0; i<this->epochs; i++){
            vector <vector<double>> y_hat = predict(X);
            if(i%100==0){
                cout <<"Epoch "<<i+1<<" MSE: "<< setprecision(10) << MSE(y_hat, Y) << "\n";
            }
            gradient_decent(X, y_hat, Y);
        }
    }

    vector <vector<double>> predict(vector<vector <double>> X){
        vector<vector<double>> essembleBiases(X.size(), vector<double>(1, this->biases));
        return Matadd(Matmul(X, this->weights), essembleBiases);
    }

    double MSE(vector <vector <double>> y_hat, vector <vector <double>> y){
        vector <double>error = Flatten(Matsub(y_hat, y));        
        double squaredError = 0;
        for(int i=0; i<error.size(); i++){
            squaredError += error[i] * error[i];
        }
        double oneOver2n = 1.0 / (2.0 * this->n);
        return oneOver2n * squaredError;
    }

    void gradient_decent(vector<vector <double>> X,vector<vector <double>> y_hat,vector<vector <double>> y){
        vector <vector<double>> dw = MatMulSca(1.0 / (this->n), Matmul(Transpose(X), Matsub(y_hat, y)));
        double db = Matsum(Flatten(Matsub(y_hat, y)));
        this->weights = Matsub(this->weights, MatMulSca(this->learning_rate, dw));
        this->biases = this->biases - this->learning_rate*db;
    }
};

int main(){
    vector<vector<double>> X = {
            {1.0, 2.0, 1.0}, // Data 1
            {2.0, 0.0, 3.0}, // Data 2
            {3.0, 1.0, 2.0}, // Data 3
            {1.0, 3.0, 0.0}, // Data 4
            {2.0, 2.0, 2.0}  // Data 5
        };

    vector<vector<double>> y = {
        {12.0},  // 2(1) + 3(2) - 1(1) + 5
        {6.0},   // 2(2) + 3(0) - 1(3) + 5
        {12.0},  // 2(3) + 3(1) - 1(2) + 5
        {16.0},  // 2(1) + 3(3) - 1(0) + 5
        {13.0}   // 2(2) + 3(2) - 1(2) + 5
    };

    LinearRegression model(0.01, 2000);

    model.fit(X, y);

    vector<vector<double>> X_test = {
        {3.0, 3.0, 1.0} 
    };

    cout << "Prediksi for [3.0, 3.0, 1.0] (Target: 19):\n";
    vector<vector<double>> prediksi = model.predict(X_test);
    printMatrix(prediksi);

    cout<<"\n\nweigts"<<endl;
    printMatrix(model.weights);
    cout<<"biases"<<endl;
    cout<<model.biases<<endl;

    return 0;
}