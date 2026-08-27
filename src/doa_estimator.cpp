// Cleaned article-oriented version.
// Kept automated benchmark methods from the articles: GCC, MLP-MH, PINN-Geom, PINN-Phase.
// --auto_exp and --quick_auto now run repeated experiments with mean/std train/validation time.

// main.cpp — 2D DOA: MLP on complex cross-spectra vs GCC-PHAT (+ multi-head slots)
// Build: g++ -O3 -std=c++17 -march=native -ffast-math -o doa_mlp_gcc main.cpp

#include <cmath>
#include <iomanip>
#include <iostream>
#include <bits/stdc++.h>
#include <sstream>


using namespace std;
using cd = complex<double>;
const double PI = 3.14159265358979323846;

// ---------- Training protocols ----------
//  fixed  – рівно epochs епох;
//  early  – early stopping за валідаційною помилкою (es_patience);
//  budget – тренування доки не вичерпано budget_sec секунд.
enum class TrainMode {
    FixedEpochs,
    EarlyStop,
    Budget
};

static inline const char* train_mode_to_cstr(TrainMode m){
    switch(m){
        case TrainMode::FixedEpochs: return "fixed";
        case TrainMode::EarlyStop:   return "early";
        case TrainMode::Budget:      return "budget";
    }
    return "early";
}

static inline TrainMode parse_train_mode(const std::string& v){
    if(v=="fixed"  || v=="fixed_epochs") return TrainMode::FixedEpochs;
    if(v=="early"  || v=="early_stop")   return TrainMode::EarlyStop;
    if(v=="budget" || v=="time")         return TrainMode::Budget;
    return TrainMode::EarlyStop;
}

// ---------- Physics regularization (PINN) mode ----------
//  Off   – без фізичного терма
//  Geom  – тільки геометричний TDOA PINN (через u_gt та геометрію)
//  Phase – тільки фазовий PINN на комплексних крос-спектрах
//  Both  – обидва терми одночасно
enum class PhysMode {
    Off,
    Geom,
    Phase,
    Both
};

static inline const char* phys_mode_to_cstr(PhysMode m){
    switch(m){
        case PhysMode::Off:   return "off";
        case PhysMode::Geom:  return "geom";
        case PhysMode::Phase: return "phase";
        case PhysMode::Both:  return "both";
    }
    return "geom";
}

// ---------- Util ----------
// Кути / різниці кутів для графіків
static inline float wrap_pi(float a){
    while(a >  PI) a -= 2.f*PI;
    while(a <= -PI) a += 2.f*PI;
    return a;
}
static inline float ang_diff_rad(float a, float b){
    return wrap_pi(a-b); // у [-pi, pi]
}
// Мінімальна різниця кутів у градусах з урахуванням кола
static inline double ang_diff_deg(double a_deg, double b_deg){
    double d = fmod((a_deg - b_deg) + 540.0, 360.0) - 180.0;
    return fabs(d);
}
static inline float rad2deg(float r){ return r*180.f/(float)PI; }
static inline float deg2rad(float d){ return d*(float)PI/180.f; }
static inline void unwrap_series(vector<float>& a){
    // робимо безстрибкову серію (in-place); очікує радіани
    for(size_t i=1;i<a.size();++i){
        float d = a[i]-a[i-1];
        if(d >  PI) a[i] -= 2.f*PI;
        if(d < -PI) a[i] += 2.f*PI;
    }
}

struct Timer {
    chrono::steady_clock::time_point t0;
    Timer(){ reset(); }
    void reset(){ t0 = chrono::steady_clock::now(); }
    double sec() const {
        return chrono::duration<double>(chrono::steady_clock::now()-t0).count();
    }
    double ms() const { return 1000.0 * sec(); }
};

// tiny formatter: fixed with p decimals
static inline std::string fmt(double v, int p=3){
    std::ostringstream ss; ss.setf(std::ios::fixed);
    ss<<std::setprecision(p)<<v; 
    return ss.str();
}

struct RNG {
    mt19937_64 gen;
    RNG(uint64_t s=1234567){ gen.seed(s); }
    double uni(){ return uniform_real_distribution<double>(0.0,1.0)(gen); }
    double norm(){ return normal_distribution<double>(0.0,1.0)(gen); }
    double uniSym(){ return uniform_real_distribution<double>(-1.0,1.0)(gen); }
    int randint(int a,int b){ return uniform_int_distribution<int>(a,b)(gen); }
};

// Guard для форматування iostream (щоб progress_bar не ламав глобальний формат виводу).
struct IosStateGuard {
    std::ios& os;
    std::ios::fmtflags flags;
    std::streamsize prec;
    explicit IosStateGuard(std::ios& s) : os(s), flags(s.flags()), prec(s.precision()) {}
    ~IosStateGuard(){ os.flags(flags); os.precision(prec); }
};

// Progress bar with ETA
// ANSI-safe clear line + CR. Якщо термінал не підтримує ANSI, все одно harmless.
static inline void _cl(void){ std::cerr<<"\r\033[2K"; }

void progress_bar(size_t i, size_t n, double elapsed_s, const char* tag="[train]"){
    IosStateGuard g(std::cerr);
    static const int W=27; // ширина шкали
    double pct = (n? (100.0*(double)(i+1)/(double)n) : 0.0);
    if(pct>100.0) pct=100.0;
    int fill = (int)llround((pct/100.0)*W);
    if(fill>W) fill=W;
    double eta = 0.0;
    if(n>0 && i+1>0){
        double rate = elapsed_s / (double)(i+1);
        eta = std::max(0.0, rate * (double)(n-(i+1)));
    }
    _cl();
    std::cerr<<tag<<" [";
    for(int k=0;k<W;k++) std::cerr<<(k<fill? '#': ' ');
    std::cerr<<"] "<<std::fixed<<setprecision(1)<<pct<<"%  elapsed "
             <<std::setprecision(1)<<elapsed_s<<"s  ETA "<<eta<<"s"<<std::flush;
}

void progress_done(double total_elapsed_s, const char* tag="[train]"){
    IosStateGuard g(std::cerr);
    static const int W=27;
    _cl();
    std::cerr<<tag<<" [";
    for(int k=0;k<W;k++) std::cerr<<'#';
    std::cerr<<"] 100.0%  elapsed "<<std::fixed<<setprecision(1)<<total_elapsed_s
             <<"s  ETA 0.0s"<<std::endl; // <- важливо: \n щоб “прибрати” рядок
}

// ---------- FFT (iterative, radix-2) ----------
void fft(vector<cd> &a, bool inv){
    int n = (int)a.size();
    static vector<int> rev; static vector<cd> roots{0,1};
    if((int)rev.size()!=n){
        int k = __builtin_ctz(n);
        rev.assign(n,0);
        for(int i=0;i<n;i++) rev[i]=(rev[i>>1]>>1)|((i&1)<<(k-1));
    }
    if((int)roots.size()<n){
        int k = __builtin_ctz(roots.size());
        roots.resize(n);
        while((1<<k)<n){
            double ang = 2*PI/(1<<(k+1));
            for(int i=1<<(k-1); i<(1<<k); ++i){
                roots[2*i]=roots[i];
                double theta = ang*(2*i+1-(1<<k));
                roots[2*i+1]=cd(cos(theta), sin(theta));
            }
            ++k;
        }
    }
    for(int i=0;i<n;i++) if(i<rev[i]) swap(a[i],a[rev[i]]);
    for(int len=1; len<n; len<<=1){
        for(int i=0;i<n;i+=2*len){
            for(int j=0;j<len;j++){
                cd u=a[i+j];
                cd v=a[i+j+len]*(inv? conj(roots[len+j]) : roots[len+j]);
                a[i+j]=u+v;
                a[i+j+len]=u-v;
            }
        }
    }
    if(inv){ for(int i=0;i<n;i++) a[i]/=n; }
}

// ---------- Fractional delay (windowed sinc FIR) ----------
vector<double> make_frac_delay_kernel(double frac, int halfTaps=16, double bw=0.9){
    // frac in samples, 0..1 (fractional part). We'll implement delay D = k + frac separately.
    // Windowed sinc (Hann), lowpass pre-emphasis (bw)
    vector<double> h(2*halfTaps+1);
    for(int n=-halfTaps; n<=halfTaps; ++n){
        double t = n - frac;
        double x = PI * t * bw;
        double sinc = (fabs(x)<1e-12)? 1.0 : sin(x)/x;
        double w = 0.5*(1.0+cos(PI*(double)n/(halfTaps+0.0)));
        h[n+halfTaps] = sinc * w;
    }
    // normalize DC gain
    double s=0; for(double v: h) s+=v;
    for(double &v: h) v/=s;
    return h;
}

void apply_delay_add(vector<double>& y, const vector<double>& x, double delay_smp, double gain){
    // y += x delayed by delay_smp samples (can be fractional), with gain
    int n = (int)x.size();
    int k = (int)floor(delay_smp);
    double frac = delay_smp - k;
    auto h = make_frac_delay_kernel(frac);
    int L = (int)h.size();
    int half = L/2;
    for(int i=0;i<n;i++){
        double acc=0.0;
        for(int t=0;t<L;t++){
            int xi = i - (t - half) - k;
            if(xi>=0 && xi<n) acc += x[xi]*h[t];
        }
        y[i] += gain*acc;
    }
}

// ---------- Geometry / GCC / features ----------
struct MicGeom {
    // Equilateral triangle centered at (0,0). Side length s; or circ radius R.
    // We'll set side so that distance between any two mics is d.
    array<array<double,2>,3> pos; // (x,y) for 3 mics
    static MicGeom equilateral(double d){
        // side = d => coordinates:
        // vertices at angles 90°, 210°, 330° scaled so pairwise dist = d
        // For equilateral, circumradius R = d / sqrt(3)
        double R = d/sqrt(3.0);
        MicGeom g;
        vector<double> ang = {PI/2, PI/2 + 2*PI/3, PI/2 + 4*PI/3};
        for(int i=0;i<3;i++){
            g.pos[i][0]= R*cos(ang[i]);
            g.pos[i][1]= R*sin(ang[i]);
        }
        return g;
    }
};

// Forward declaration: used by refine_dir_gcc_window() which appears before the definition below.
array<double,2> direction_from_taus(const MicGeom& g, double c,
                                    double tau12, double tau13, double tau23);

array<double,2> unit_from_angle(double az){
    return {cos(az), sin(az)};
}
double angle_from_unit(array<double,2> u){
    return atan2(u[1], u[0]);
}

double dot2(const array<double,2>& a, const array<double,2>& b){ return a[0]*b[0]+a[1]*b[1]; }
array<double,2> normalize2(array<double,2> v){
    double n = hypot(v[0], v[1]); if(n<1e-12) return {1,0};
    return {v[0]/n, v[1]/n};
}


static inline double clamp_unit_safe(double x){
    if(!std::isfinite(x)) return 0.0;
    if(x < -1.0) return -1.0;
    if(x >  1.0) return  1.0;
    return x;
}

static inline double angle_deg_safe(double dot){
    return std::acos(clamp_unit_safe(dot)) * 180.0 / PI;
}

static inline bool finite2(const std::array<float,2>& u){
    return std::isfinite(u[0]) && std::isfinite(u[1]);
}

// GCC weighting family (Knapp & Carter 1976):
//   CC   : R = X conj(Y)                         (plain cross-correlation, no weighting)
//   PHAT : R = X conj(Y) / |X conj(Y)|           (phase transform / whitening)
//   ROTH : R = X conj(Y) / |X|^2                 (Roth processor)
//   SCOT : R = X conj(Y) / sqrt(|X|^2 |Y|^2)     (smoothed coherence transform)
enum class GccWeight { CC, PHAT, ROTH, SCOT };

// Generalized cross-correlation TDOA with selectable weighting.
double gcc_tau_weighted(const vector<double>& x, const vector<double>& y, int nfft, double fs, GccWeight wt){
    int N = nfft;
    vector<cd> X(N), Y(N);
    for(int i=0;i<N;i++){
        double wx = (i<(int)x.size()? x[i] : 0.0);
        double wy = (i<(int)y.size()? y[i] : 0.0);
        X[i] = cd(wx,0.0);
        Y[i] = cd(wy,0.0);
    }
    fft(X,false); fft(Y,false);
    vector<cd> R(N);
    const double eps=1e-12;
    for(int i=0;i<N;i++){
        cd num = X[i] * conj(Y[i]);
        double w;
        switch(wt){
            case GccWeight::CC:   w = 1.0; break;
            case GccWeight::PHAT: { double m=abs(num); w = (m>eps? 1.0/m : 0.0); } break;
            case GccWeight::ROTH: { double m=norm(X[i]); w = (m>eps? 1.0/m : 0.0); } break; // norm()=|X|^2
            case GccWeight::SCOT: { double m=sqrt(norm(X[i])*norm(Y[i])); w = (m>eps? 1.0/m : 0.0); } break;
            default: w = 1.0;
        }
        R[i] = num * w;
    }
    fft(R,true);
    
    // 1) шукаємо цілий пік
    int k = 0;
    double vmax = R[0].real();
    for(int i=1;i<N;i++){
        double v = R[i].real();
        if (v > vmax){
            vmax = v;
            k = i;
        }
    }

    // 2) перетворюємо в "лінійний" лаг
    if (k > N/2) k -= N;   // тепер k в діапазоні [-N/2, N/2]

    // 3) пароболічна інтерполяція навколо піка
    // індекси сусідів у циклічному сенсі
    // (k0,k2 neighbour indices are computed inline via wrapN below)
    // значення кореляції в сусідах (у вже "розмотаному" вигляді лаг у нас k,
    // але для значень можна взяти просто real() з відповідних місць)
    // Wrap indices into [0,N) robustly (k may be negative after unwrapping).
    auto wrapN = [N](int idx){ int m = idx % N; if(m < 0) m += N; return m; };
    double y0 = R[wrapN(k-1)].real();
    double y1 = R[wrapN(k)].real();
    double y2 = R[wrapN(k+1)].real();

    // зсув вершини параболи від цілого піка
    double denom = (y0 - 2.0*y1 + y2);
    double delta = 0.0;
    if (fabs(denom) > 1e-12)
        delta = 0.5 * (y0 - y2) / denom;   // в семплах, у діапазоні приблизно [-0.5, 0.5]

    double lag = (double)k + delta;
    return lag / fs;
}

// Backward-compatible PHAT wrapper (existing callers keep working unchanged).
double gcc_phat_tau(const vector<double>& x, const vector<double>& y, int nfft, double fs){
    return gcc_tau_weighted(x, y, nfft, fs, GccWeight::PHAT);
}

// GCC-PHAT peak search, but restricted to a window around expected tau (helps in multi-source mixtures).
// tau0_s: expected delay (seconds) for the desired source; win_s: half-window (seconds).
double gcc_phat_tau_window(const vector<double>& x, const vector<double>& y, int nfft, double fs,
                           double tau0_s, double win_s){
    int N = nfft;
    vector<cd> X(N), Y(N);
    for(int i=0;i<N;i++){
        double wx = (i<(int)x.size()? x[i] : 0.0);
        double wy = (i<(int)y.size()? y[i] : 0.0);
        X[i] = cd(wx,0.0);
        Y[i] = cd(wy,0.0);
    }
    fft(X,false); fft(Y,false);
    vector<cd> R(N);
    for(int i=0;i<N;i++){
        cd num = X[i] * conj(Y[i]);
        double mag = abs(num);
        R[i] = (mag>1e-12? num/mag : cd(0,0));
    }
    fft(R,true);

    // expected lag in samples (can be fractional)
    double k0 = tau0_s * fs;
    int w = (int)ceil(win_s * fs);
    w = max(1, min(w, N/2-2));

    // scan only lags within [k0-w, k0+w]
    int best_i = 0;
    double best_v = -1e300;
    int kmin = (int)floor(k0) - w;
    int kmax = (int)ceil(k0) + w;
    for(int i=0;i<N;i++){
        int lag = (i<=N/2? i : i-N); // [-N/2, N/2]
        if(lag < kmin || lag > kmax) continue;
        double v = R[i].real();
        if(v > best_v){ best_v = v; best_i = i; }
    }

    // quadratic interpolation around best_i (wrap-safe)
    int im1 = (best_i-1+N)%N;
    int ip1 = (best_i+1)%N;
    double y0 = R[im1].real();
    double y1 = R[best_i].real();
    double y2 = R[ip1].real();
    double denom = (y0 - 2.0*y1 + y2);
    double delta = 0.0;
    if (fabs(denom) > 1e-12) delta = 0.5 * (y0 - y2) / denom; // ~[-0.5,0.5]

    int k = best_i;
    if(k > N/2) k -= N;
    double lag = (double)k + delta;
    return lag / fs;
}

inline double expected_tau_ij(const MicGeom& g, double c, int i, int j, const array<double,2>& u){
    // Far-field plane wave: t_i = -(pos_i · u)/c  => tau_ij = t_i - t_j = -(pos_i - pos_j)·u / c
    array<double,2> d = { g.pos[i][0]-g.pos[j][0], g.pos[i][1]-g.pos[j][1] };
    return -dot2(d, u) / c;
}

// Refine an initial direction guess u0 by running GCC-PHAT but forcing the peak search
// near the expected delays produced by u0 (per-pair window search).
array<double,2> refine_dir_gcc_window(const MicGeom& g, double c,
                                      const vector<double>& x0, const vector<double>& x1, const vector<double>& x2,
                                      int nfft, double fs, array<double,2> u0,
                                      double win_s){
    u0 = normalize2(u0);
    double tau12_0 = expected_tau_ij(g,c,0,1,u0);
    double tau13_0 = expected_tau_ij(g,c,0,2,u0);
    double tau23_0 = expected_tau_ij(g,c,1,2,u0);

    double tau12 = gcc_phat_tau_window(x0,x1,nfft,fs,tau12_0,win_s);
    double tau13 = gcc_phat_tau_window(x0,x2,nfft,fs,tau13_0,win_s);
    double tau23 = gcc_phat_tau_window(x1,x2,nfft,fs,tau23_0,win_s);

    return direction_from_taus(g,c,tau12,tau13,tau23);
}

// GCC baseline: estimate direction from 3 microphone signals using GCC-PHAT delays,
// then optionally refine the peak search in a small window around the expected delays.
static array<double,2> gcc_direction_3mic(const MicGeom& g, double c,
                                         const vector<double>& x0,
                                         const vector<double>& x1,
                                         const vector<double>& x2,
                                         int nfft, double fs,
                                         double refine_win_ms = 1.5)
{
    // Coarse delays
    double tau12 = gcc_phat_tau(x0, x1, nfft, fs);
    double tau13 = gcc_phat_tau(x0, x2, nfft, fs);
    double tau23 = gcc_phat_tau(x1, x2, nfft, fs);

    array<double,2> u0 = direction_from_taus(g, c, tau12, tau13, tau23);
    // Refine (windowed search around expected delays from u0)
    double win_s = std::max(0.1, refine_win_ms) * 1e-3;
    return refine_dir_gcc_window(g, c, x0, x1, x2, nfft, fs, u0, win_s);
}

// From pairwise taus -> direction u (unit) via LS in far-field: (ri - rj)·u = c * tau_ij
// We have 3 mics => 3 pairs, but only 2 independent equations; solve LS and normalize.
array<double,2> direction_from_taus(const MicGeom& g, double c, double tau12, double tau13, double tau23){
    // Equations for pairs (1,2), (1,3), (2,3)
    // A u = b
    vector<array<double,2>> A;
    vector<double> b;
    auto addEq = [&](int i,int j,double tau){
        array<double,2> d = { g.pos[i][0]-g.pos[j][0], g.pos[i][1]-g.pos[j][1] };
        A.push_back(d);
        b.push_back(c*tau);
    };
    addEq(0,1,tau12);
    addEq(0,2,tau13);
    addEq(1,2,tau23);
    // LS: u = (A^T A)^{-1} A^T b
    double ata00=0, ata01=0, ata11=0, atb0=0, atb1=0;
    for(size_t k=0;k<A.size();++k){
        double a0=A[k][0], a1=A[k][1];
        ata00 += a0*a0;
        ata01 += a0*a1;
        ata11 += a1*a1;
        atb0  += a0*b[k];
        atb1  += a1*b[k];
    }
    double det = ata00*ata11 - ata01*ata01;
    if(fabs(det)<1e-12) return {1,0};
    double inv00= ata11/det, inv01= -ata01/det, inv11= ata00/det;
    array<double,2> u = { -(inv00*atb0 + inv01*atb1), -(inv01*atb0 + inv11*atb1) };
    return normalize2(u);
}

// ---------- Feature extraction: complex cross-spectra of all mic pairs ----------
struct FeatConf{
    int nfft=1024;
    int hop=512;
    double fs=48000.0;
    double fmax=6000.0;
    int frames=1; // one frame per sample for simplicity
    double scale=1e-3;  // для tanh
    bool   phat=false;
    int    norm_mode=1;  // 0=none, 1=tanh, 2=zscore
    bool   zscore_online=true; // збирати статистику під час тренування
    // Backward-compatible aliases (some experimental branches used these names)
    int    feat_norm=1;
    bool   feat_zscore_online=true;
    bool   useAdditionalInputs = false;
};
struct Features {
    // For pairs (0,1), (0,2), (1,2); take bins up to fmax; store complex as [Re,Im]
    vector<float> x; // size = pairs * bins * 2
};

struct OnlineStats {
    std::vector<double> mean, m2;
    std::vector<uint64_t> cnt;

    void reset(size_t n){
        mean.assign(n, 0.0);
        m2.assign(n, 0.0);
        cnt.assign(n, 0);
    }
    void add(size_t i, double x){
        uint64_t c = ++cnt[i];
        double d = x - mean[i];
        mean[i] += d / double(c);
        double d2 = x - mean[i];
        m2[i] += d * d2;
    }
    double mu(size_t i) const { return mean[i]; }
    double sigma(size_t i) const {
        return (cnt[i] > 1)
            ? std::sqrt(std::max(1e-12, m2[i] / double(cnt[i]-1)))
            : 1.0;
    }
};
static OnlineStats g_feat_mu_re;
static OnlineStats g_feat_mu_im;


// --- Small helper: convert vector<array<double,2>> -> vector<array<float,2>> ---
static inline vector<array<float,2>>
u2f(const vector<array<double,2>>& in){
    vector<array<float,2>> out; out.reserve(in.size());
    for(const auto& a : in){
        out.push_back({ (float)a[0], (float)a[1] });
    }
    return out;
}

Features crossspectra_features(const vector<vector<double>>& sig, const FeatConf& C){
    int Pairs[3][2] = {{0,1},{0,2},{1,2}};
    int N = C.nfft;
    int maxBin = (int)floor(C.fmax * N / C.fs);
    maxBin = max(1, min(N/2, maxBin));

    vector<float> out;
    // 3 cross-spectra (pairs) + 3 individual mic spectra, each complex (Re,Im)
    out.reserve((C.useAdditionalInputs ? 6 : 3) * maxBin * 2);

    vector<cd> X(N), Y(N);
    // --- cross-spectra for mic pairs (0,1), (0,2), (1,2) ---
    for(int p=0; p<3; ++p){
        int i = Pairs[p][0], j = Pairs[p][1];
        // заповнюємо вектори
        for(int k=0;k<N;k++){
            double wi = (k < (int)sig[i].size()) ? sig[i][k] : 0.0;
            double wj = (k < (int)sig[j].size()) ? sig[j][k] : 0.0;
            X[k] = cd(wi, 0.0);
            Y[k] = cd(wj, 0.0);
        }
        fft(X, false);
        fft(Y, false);
        for(int b=1; b<=maxBin; ++b){
            cd cs = X[b] * conj(Y[b]);
            if (C.phat) {
                double mag = std::abs(cs);
                if (mag > 1e-12)
                    cs /= mag;
                else
                    cs = cd(0.0, 0.0);
            }
            out.push_back((float)cs.real());
            out.push_back((float)cs.imag());
        }
    }

    if (C.useAdditionalInputs)
    {
        // --- individual spectra for each microphone (complex FFT bins) ---
        {
            vector<cd> Xm(N);
            for (int m = 0; m < 3; ++m) {
                // копіюємо часовий сигнал мікрофона m у буфер і рахуємо FFT
                for (int k = 0; k < N; ++k) {
                    double w = (k < (int)sig[m].size()) ? sig[m][k] : 0.0;
                    Xm[k] = cd(w, 0.0);
                }
                fft(Xm, false);
                for (int b = 1; b <= maxBin; ++b) {
                    cd v = Xm[b];
                    out.push_back((float)v.real());
                    out.push_back((float)v.imag());
                }
            }
        }
    }

    // --- нормалізація по перемикачу ---
    if (C.norm_mode == 0) {
        for (float &v : out) v *= C.scale;
    }
    else if (C.norm_mode == 1) {
        // 1) tanh як зараз
        for (float &v : out)
            v = (float)std::tanh(v * C.scale);
    }
    else if (C.norm_mode == 2) {
        // 2) z-score з тренувальної вибірки
        // ініціалізуємо стату, якщо порожня
        if (g_feat_mu_re.cnt.empty()) {
            g_feat_mu_re.reset(out.size());
            g_feat_mu_im.reset(out.size());
        }
        for (size_t idx = 0; idx < out.size(); idx += 2) {
            if (C.zscore_online) {
                g_feat_mu_re.add(idx,   out[idx]);
                g_feat_mu_im.add(idx+1, out[idx+1]);
            }
            double zr = (out[idx]   - g_feat_mu_re.mu(idx))   / g_feat_mu_re.sigma(idx);
            double zi = (out[idx+1] - g_feat_mu_im.mu(idx+1)) / g_feat_mu_im.sigma(idx+1);
            out[idx]   = (float)zr;
            out[idx+1] = (float)zi;
        }
    }

    return { std::move(out) };
}

// ---------- MLP (2 hidden layers), Adam ----------
static bool g_phase_phat = false; // PHAT-whitened (unit-magnitude) phase loss
static bool g_dump_errors = false; // dump per-sample error distributions for histograms
static double g_min_sep_deg = 10.0; // minimum angular separation between sources (deg)
static bool   g_calib_conf  = false; // train confidence s_k to predict angular accuracy
static double g_calib_sigma = 15.0;  // deg scale for reliability target exp(-err/sigma)
// Source signal character. tone=narrowband sine (SRP-ideal); broadband=band noise;
// harmonic=fundamental+harmonics; noisy=tone buried in strong noise.
enum class SigMode { Tone, Broadband, Harmonic, Noisy };
static SigMode g_sig_mode = SigMode::Tone;

// Append a method's per-sample angular errors to a long-format CSV
// (method, nsrc, snr_db, repeat, error_deg) for later histogram plotting.
static void dump_amp_hist(const std::string& path, const std::string& method,
                          int nsrc, double snr_db, int repeat,
                          const std::vector<double>& ap, const std::vector<double>& ag){
    if(!g_dump_errors || ap.empty() || ap.size()!=ag.size()) return;
    std::ofstream f(path, std::ios::app);
    if(!f.is_open()) return;
    f << std::setprecision(9);
    for(size_t i=0;i<ap.size();++i)
        f << method << "," << nsrc << "," << snr_db << "," << repeat << "," << ap[i] << "," << ag[i] << "\n";
}
static void dump_error_hist(const std::string& path, const std::string& method,
                            int nsrc, double snr_db, int repeat,
                            const std::vector<double>& errs,
                            const std::vector<double>& confs = {}){
    if(!g_dump_errors || errs.empty()) return;
    std::ofstream f(path, std::ios::app);
    if(!f.is_open()) return;
    f << std::setprecision(9);
    const bool has_c = (confs.size()==errs.size());
    for(size_t i=0;i<errs.size();++i){
        f << method << "," << nsrc << "," << snr_db << "," << repeat << "," << errs[i]
          << "," << (has_c? confs[i] : -1.0) << "\n";
    }
}
static bool g_optimal_match = false; // Hungarian (optimal) training assignment
static std::vector<int> hungarian_min_cost(const std::vector<std::vector<double>>& cost); // fwd decl
// ============================================================================
// Physics-informed 1-D CNN on SRP-PHAT angular maps (paper A).
// Input : peak-normalized SRP map over an azimuth grid (length G, circular).
// Output: a refined "heatmap" of the same length G; sources are its peaks.
// Training target: sum of narrow circular Gaussian bumps at the true azimuths.
// This directly exploits the multi-source structure that a dense SRP map makes
// explicit, while the physics-informed regularizers (geometry / phase) act on
// the peaks extracted from the refined map.
// ============================================================================
struct SrpCNN {
    int G = 180;              // grid length (azimuth bins)
    int C = 16;               // hidden channels
    int Ksz = 9;              // conv kernel (odd), circular padding
    // Two conv layers: 1 -> C (relu) -> 1 (linear heatmap logit)
    std::vector<float> W1, b1;    // [C][Ksz], [C]
    std::vector<float> W2, b2;    // [C][Ksz], [1]
    // Adam state
    std::vector<float> mW1,vW1,mb1,vb1,mW2,vW2,mb2,vb2;
    std::uint64_t adam_t = 0;

    SrpCNN(int grid=180, int channels=16, int ksize=9, std::uint64_t seed=1234)
        : G(grid), C(channels), Ksz(ksize|1) {
        RNG rng((unsigned)seed);
        auto rnd=[&](float s){ return (float)(rng.norm()*s); };
        W1.assign(C*Ksz,0); b1.assign(C,0);
        W2.assign(C*Ksz,0); b2.assign(1,0);
        float s1=std::sqrt(2.0f/Ksz), s2=std::sqrt(2.0f/(C*Ksz));
        for(auto&w:W1) w=rnd(s1);
        for(auto&w:W2) w=rnd(s2);
        mW1.assign(W1.size(),0); vW1.assign(W1.size(),0); mb1.assign(b1.size(),0); vb1.assign(b1.size(),0);
        mW2.assign(W2.size(),0); vW2.assign(W2.size(),0); mb2.assign(b2.size(),0); vb2.assign(b2.size(),0);
    }
    static int wrap(int i, int n){ int m=i%n; if(m<0)m+=n; return m; }

    // Forward: returns refined heatmap h (length G) and caches hidden activations.
    void forward(const std::vector<float>& x, std::vector<float>& hid, std::vector<float>& out) const {
        const int R=Ksz/2;
        hid.assign(C*G, 0.0f);
        for(int c=0;c<C;c++){
            for(int g=0; g<G; ++g){
                float acc=b1[c];
                for(int k=-R;k<=R;k++) acc += W1[c*Ksz+(k+R)] * x[wrap(g+k,G)];
                hid[c*G+g] = acc>0? acc : 0.0f; // ReLU
            }
        }
        out.assign(G, 0.0f);
        for(int g=0; g<G; ++g){
            float acc=b2[0];
            for(int c=0;c<C;c++){
                for(int k=-R;k<=R;k++) acc += W2[c*Ksz+(k+R)] * hid[c*G+wrap(g+k,G)];
            }
            out[g]=acc; // linear heatmap (target is in [0,1]); use MSE
        }
    }

    // One SGD/Adam step on MSE(out, target). Returns loss. dOut_extra optionally
    // adds an external gradient on the output (used by physics regularizers).
    float train_step(const std::vector<float>& x, const std::vector<float>& target,
                     float lr, const std::vector<float>* dOut_extra=nullptr,
                     float extra_loss=0.0f){
        const int R=Ksz/2;
        std::vector<float> hid, out;
        forward(x, hid, out);
        // MSE loss + gradient on output
        std::vector<float> dOut(G,0.0f);
        float L=0.0f;
        for(int g=0; g<G; ++g){ float e=out[g]-target[g]; L+=0.5f*e*e; dOut[g]=e; }
        if(dOut_extra) for(int g=0; g<G; ++g) dOut[g]+=(*dOut_extra)[g];
        // Backprop to W2,b2 and hidden
        std::vector<float> gW2(W2.size(),0), gb2(1,0), dHid(C*G,0.0f);
        for(int g=0; g<G; ++g){
            float d=dOut[g]; gb2[0]+=d;
            for(int c=0;c<C;c++){
                for(int k=-R;k<=R;k++){
                    int gg=wrap(g+k,G);
                    gW2[c*Ksz+(k+R)] += d*hid[c*G+gg];
                    dHid[c*G+gg]     += d*W2[c*Ksz+(k+R)];
                }
            }
        }
        // Backprop through ReLU to W1,b1
        std::vector<float> gW1(W1.size(),0), gb1(C,0);
        for(int c=0;c<C;c++){
            for(int g=0; g<G; ++g){
                float dh=dHid[c*G+g];
                if(hid[c*G+g]<=0.0f) continue; // ReLU gate
                gb1[c]+=dh;
                for(int k=-R;k<=R;k++) gW1[c*Ksz+(k+R)] += dh*x[wrap(g+k,G)];
            }
        }
        // Adam
        const float b1_=0.9f,b2_=0.999f,eps=1e-8f;
        const int t=(int)(++adam_t);
        auto adam=[&](std::vector<float>&W,std::vector<float>&g,std::vector<float>&m,std::vector<float>&v){
            for(size_t i=0;i<W.size();++i){
                m[i]=b1_*m[i]+(1-b1_)*g[i];
                v[i]=b2_*v[i]+(1-b2_)*g[i]*g[i];
                float mh=m[i]/(1-std::pow(b1_,t)), vh=v[i]/(1-std::pow(b2_,t));
                W[i]-=lr*mh/(std::sqrt(vh)+eps);
            }
        };
        adam(W2,gW2,mW2,vW2); adam(b2,gb2,mb2,vb2);
        adam(W1,gW1,mW1,vW1); adam(b1,gb1,mb1,vb1);
        return L + extra_loss;
    }
};

struct MLP {
    int in, h1, h2, out; // out=2 (one-source) або out=slots*base (multi-head)
    // Output layout, stored in the model so inference never has to guess it.
    // per_slot = 3 (ux,uy,s) when no_amp, else 4 (ux,uy,s,a); plus emb_dim.
    bool no_amp_ = false;
    int  emb_dim_ = 0;
    // Global Adam timestep, owned by the model so bias-correction is monotonic
    // ACROSS epochs. Previously a per-epoch local counter reset t->1 each epoch
    // while momentum states persisted, corrupting the update scale at epoch bounds.
    std::uint64_t adam_t = 0;
    vector<float> W1, b1, W2, b2, W3, b3;
    std::vector<float> h1v, h2v; // activations (post-act)
    std::vector<float> z1_pre, z2_pre; // NEW: pre-activation caches
    // Adam states
    vector<float> mW1,vW1, mB1,vB1, mW2,vW2, mB2,vB2, mW3,vW3, mB3,vB3;
    MLP(int in_, int h1_, int h2_, int out_=2, std::uint64_t init_seed=123):in(in_),h1(h1_),h2(h2_),out(out_){
        // init_seed controls weight initialization. Passing a repetition-dependent
        // seed (shared across MLP/PINN variants within one repetition) makes the
        // repeats genuine independent initializations while keeping the paired
        // comparison valid.
        RNG rng((unsigned)init_seed);
        auto rnd=[&](){ return (float)(rng.norm()*0.02); };
        W1.assign(h1*in,0); b1.assign(h1,0);
        W2.assign(h2*h1,0); b2.assign(h2,0);
        W3.assign(out*h2,0); b3.assign(out,0);
        for(auto& w: W1) w=rnd();
        for(auto& w: W2) w=rnd();
        for(auto& w: W3) w=rnd();
        mW1.assign(W1.size(),0); vW1.assign(W1.size(),0);
        mW2.assign(W2.size(),0); vW2.assign(W2.size(),0);
        mW3.assign(W3.size(),0); vW3.assign(W3.size(),0);
        mB1.assign(b1.size(),0); vB1.assign(b1.size(),0);
        mB2.assign(b2.size(),0); vB2.assign(b2.size(),0);
        mB3.assign(b3.size(),0); vB3.assign(b3.size(),0);
    }
    // Record the output layout so forward_slots() never guesses it.
    void set_layout(bool no_amp, int emb_dim){ no_amp_=no_amp; emb_dim_=emb_dim; }
    static inline float relu(float x){ return x>0? x:0; }
    static inline float drelu(float x){ return x>0? 1.0f:0.0f; }

    array<float,2> forward(const vector<float>& x,
                           vector<float>* h1o=nullptr, vector<float>* h2o=nullptr) const {
        vector<float> h_1(h1), h_2(h2);
        // h1 = relu(W1*x + b1)
        for(int i=0;i<h1;i++){
            double s=b1[i];
            const float* w=&W1[i*in];
            for(int j=0;j<in;j++) s += w[j]*x[j];
            h_1[i]=relu((float)s);
        }
        // h2
        for(int i=0;i<h2;i++){
            double s=b2[i];
            const float* w=&W2[i*h1];
            for(int j=0;j<h1;j++) s += w[j]*h_1[j];
            h_2[i]=relu((float)s);
        }
        // out (linear), then normalize to unit vector
        array<float,2> o;
        for(int i=0;i<2;i++){
            double s=b3[i];
            const float* w=&W3[i*h2];
            for(int j=0;j<h2;j++) s += w[j]*h_2[j];
            o[i]=(float)s;
        }
        float n = hypot(o[0], o[1]); if(n<1e-9){ o={1.0f,0.0f}; } else { o[0]/=n; o[1]/=n; }
        if(h1o) *h1o = move(h_1);
        if(h2o) *h2o = move(h_2);
        return o;
    }

    struct Slot { array<float,2> u; float s; float a; std::vector<float> emb; float u_rawnorm=1.0f; }; // multi-head вихід (+ embedding); u_rawnorm = ||z_uxuy|| before normalization

    // Multi-head forward: повертає K слотів (ux,uy нормалізуємо; s=sigmoid; a=softplus)
    vector<Slot> forward_slots(const vector<float>& x, int K, bool no_amp_arg=false) const {
        // Layout is taken from the model (no_amp_/emb_dim_), NOT from the caller,
        // so training and inference can never disagree on the slot width. The
        // no_amp_arg parameter is kept only for backward compatibility and is
        // ignored in favour of the stored layout.
        (void)no_amp_arg;
        const bool no_amp = no_amp_;
        vector<float> h(h2,0), h1v(h1,0);
        // layer1
        for(int i=0;i<h1;i++){
            float acc=b1[i];
            const float* Wi=&W1[i*in];
            for(int j=0;j<in;j++) acc += Wi[j]*x[j];
            // GELU-lite
            h1v[i] = acc*0.5f*(1.0f+tanhf(0.7978846f*(acc+0.044715f*acc*acc*acc)));
        }
        // layer2
        for(int i=0;i<h2;i++){
            float acc=b2[i];
            const float* Wi=&W2[i*h1];
            for(int j=0;j<h1;j++) acc += Wi[j]*h1v[j];
            // ReLU
            h[i] = acc>0? acc: 0;
        }
        // head — layout is fixed by the model:
        const int base = no_amp ? 3 : 4;
        const int perSlot = base + emb_dim_;
        if(K<=0) K = (perSlot>0 ? out/perSlot : 0);
        // Hard invariant: the head width must match K*perSlot exactly.
        if(out != K*perSlot){
            throw std::runtime_error("MLP::forward_slots: output layout mismatch (out="
                + std::to_string(out) + ", K=" + std::to_string(K)
                + ", perSlot=" + std::to_string(perSlot) + ")");
        }
        vector<float> z(out,0);
        for(int i=0;i<out;i++){
            float acc=b3[i];
            const float* Wi=&W3[i*h2];
            for(int j=0;j<h2;j++) acc += Wi[j]*h[j];
            z[i]=acc;
        }
        auto sigmoid = [](float v){ return 1.0f/(1.0f+expf(-v)); };
        auto softplus = [](float v){ return log1pf(expf(v)); };
        vector<Slot> slots(K);
        //int Ksafe = (usedOut/4);
        //for(int k=0;k<Ksafe;k++){
        //    float ux = z[k*4+0], uy = z[k*4+1];
        //    float s  = sigmoid(z[k*4+2]);
        //    float a  = softplus(z[k*4+3]);
        //    float n = sqrtf(max(1e-12f, ux*ux+uy*uy));
        //    ux/=n; uy/=n;
        //    slots.push_back({{ux,uy}, s, a});
        //}
        const int emb_dim = emb_dim_;
        for(int k=0;k<K;k++){
            int o = perSlot*k;

            float ux = z[o+0];
            float uy = z[o+1];
            float ss = 1.0f / (1.0f + expf(-z[o+2]));   // confidence
            float aa = 1.0f;
            if(!no_amp){
                aa = log1pf(expf(z[o+3]));  // softplus amplitude
            }
            float n = hypotf(ux, uy);
            float rawnorm = n;
            if(n<1e-9f){ ux=1; uy=0; rawnorm=1e-9f; } else { ux/=n; uy/=n; }
            std::vector<float> emb;
            if(emb_dim>0){
                emb.resize(emb_dim);
                float nn=0.0f;
                for(int d=0; d<emb_dim; ++d){ float v=z[o+base+d]; emb[d]=v; nn += v*v; }
                nn = sqrtf(std::max(1e-12f, nn));
                for(int d=0; d<emb_dim; ++d) emb[d] /= nn;
            }
            slots[k] = { {ux,uy}, ss, aa, std::move(emb), rawnorm };
        }
        return slots;
    }

    array<float,2> forward_best(const vector<float>& x, int K) const {
        auto slots = forward_slots(x, K);
        int best = -1; float sbest = -1;
        for (int k=0; k<(int)slots.size(); ++k) {
            if (slots[k].s > sbest) { sbest = slots[k].s; best = k; }
        }
        if (best < 0) return {1.f, 0.f};
        return { slots[best].u[0], slots[best].u[1] };
    }

    // One step Adam
    void adam_update(vector<float>& W, vector<float>& b,
                     vector<float>& gW, vector<float>& gB,
                     vector<float>& mW, vector<float>& vW,
                     vector<float>& mB, vector<float>& vB,
                     float lr, float beta1, float beta2, float eps, int t){
        float b1t = 1.0f - pow(beta1, t);
        float b2t = 1.0f - pow(beta2, t);
        for(size_t i=0;i<W.size();++i){
            mW[i] = beta1*mW[i] + (1.0f-beta1)*gW[i];
            vW[i] = beta2*vW[i] + (1.0f-beta2)*gW[i]*gW[i];
            float mhat = mW[i]/b1t, vhat = vW[i]/b2t;
            W[i] -= lr * mhat/(sqrt(vhat)+eps);
        }
        for(size_t i=0;i<b.size();++i){
            mB[i] = beta1*mB[i] + (1.0f-beta1)*gB[i];
            vB[i] = beta2*vB[i] + (1.0f-beta2)*gB[i]*gB[i];
            float mhat = mB[i]/b1t, vhat = vB[i]/b2t;
            b[i] -= lr * mhat/(sqrt(vhat)+eps);
        }
    }

    // Backward on a single sample (MSE on unit vectors + cosine penalty)
    float backward(const vector<float>& x, const array<float,2>& ytrue,
                   float lr, int t){
        vector<float> h_1, h_2;
        auto y = forward(x,&h_1,&h_2);
        // loss = ||y - ytrue||^2 + lambda*(1 - cos(y,ytrue))
        float lambda=0.5f;
        float e0 = y[0]-ytrue[0], e1 = y[1]-ytrue[1];
        float mse = e0*e0 + e1*e1;
        float cosv = (y[0]*ytrue[0] + y[1]*ytrue[1]);
        cosv = max(-1.0f, min(1.0f, cosv));
        float loss = mse + lambda*(1.0f - cosv);

        // dL/dy
        float d0 = 2*e0 - lambda*(ytrue[0] - cosv*y[0]);
        float d1 = 2*e1 - lambda*(ytrue[1] - cosv*y[1]);

        // Backprop through normalization y = z/||z||. Approximate by treating as linear near unit norm.
        // We'll use gradient on pre-normalized logits z: g = (I - y y^T) * d
        float yy = y[0]*d0 + y[1]*d1;
        float g0 = d0 - yy*y[0];
        float g1 = d1 - yy*y[1];

        // Grad for W3,b3
        vector<float> gW3(W3.size(),0), gB3(b3.size(),0);
        for(int i=0;i<2;i++){
            float gi = (i==0? g0 : g1);
            gB3[i] += gi;
            for(int j=0;j<h2;j++) gW3[i*h2+j] += gi*h_2[j];
        }
        // Back to h2
        vector<float> gh2(h2,0);
        for(int j=0;j<h2;j++){
            double s=0;
            s += g0*W3[0*h2+j];
            s += g1*W3[1*h2+j];
            gh2[j]=(float)s * (h_2[j]>0?1.0f:0.0f);
        }
        // Grad W2,b2
        vector<float> gW2(W2.size(),0), gB2(b2.size(),0);
        for(int i=0;i<h2;i++){
            gB2[i]+=gh2[i];
            for(int j=0;j<h1;j++) gW2[i*h1+j]+=gh2[i]*h_1[j];
        }
        // Back to h1
        vector<float> gh1(h1,0);
        for(int j=0;j<h1;j++){
            double s=0;
            for(int i=0;i<h2;i++) s += gh2[i]*W2[i*h1+j];
            gh1[j]=(float)s * (h_1[j]>0?1.0f:0.0f);
        }
        // Grad W1,b1
        vector<float> gW1(W1.size(),0), gB1(b1.size(),0);
        for(int i=0;i<h1;i++){
            gB1[i]+=gh1[i];
            const float* xptr = x.data();
            float* w = &gW1[i*in];
            for(int j=0;j<in;j++) w[j]+=gh1[i]*xptr[j];
        }
        // Adam update
        float beta1=0.9f,beta2=0.999f,eps=1e-8f;
        (void)t; const int t_adam=(int)(++adam_t);
        adam_update(W3,b3,gW3,gB3,mW3,vW3,mB3,vB3, lr,beta1,beta2,eps,t_adam);
        adam_update(W2,b2,gW2,gB2,mW2,vW2,mB2,vB2, lr,beta1,beta2,eps,t_adam);
        adam_update(W1,b1,gW1,gB1,mW1,vW1,mB1,vB1, lr,beta1,beta2,eps,t_adam);
        return loss;
    }

    // ---- Multi-head: один батч-апдейт по одному семплу (K слотів проти N GT) ----
    // Greedy matching, BCE(pos_weight) по s (+ coverage), Huber по a, cosine по u. Повний backprop у W1/W2/W3.
    float backward_multihead(const vector<float>& x,
                             const vector<array<float,2>>& u_gt,
                             const vector<double>& a_gt_in,
                             int K, float lr, int step,
                             float w_ang=1.5f, float w_a=1.0f, float w_s=3.0f, float w_rep=0.01f,
                             float pos_w=1.5f, float w_cov=0.10f,
                             float w_rank=0.5f, float m_rank=0.10f,
                             const std::array<double,3>* taus_obs = nullptr,               // істинні τ з генератора (опц.)
                             const std::array<std::array<double,2>,3>* mic_pos = nullptr,  // позиції мікрофонів
                             double c = 343.0,
                             float w_phys = 0.0f,                                          // вага τ-терму
                             PhysMode phys_mode = PhysMode::Geom,
                             // --- Phase physics from the observed cross-spectrum phase ---
                             float w_phase = 0.0f,     // вага фазового терму
                             int feat_pairs = 3,        // к-ть пар у x (3 або 6)
                             int feat_bins = 0,         // к-ть бінів на пару
                             double fs = 48000.0,
                             int nfft = 1024,
                             // --- simple amplitude/energy regularizer (uses individual spectra if available) ---
                             float w_att = 0.0f,        // вага "attenuation" терму
                             // --- identity embedding ---
                             int emb_dim = 0,           // розмір embedding, 0=off
                             float w_contrast = 0.0f,   // вага простого contrastive терму
                             const std::vector<std::vector<float>>* prevEmbByGT = nullptr, // (опц.) прототипи на GT-індекси
                             const std::vector<int>* prevSlotByGT = nullptr,           // (опц.) GT->prev slot (інерція)
                             float inertia_match = 0.0f,                                // [0..1] сила інерції при матчінгу
                             float w_track_emb_cost = 0.0f,                             // вага embedding-ідентичності в матчінгу
                             float track_emb_scale_deg = 30.0f,                         // масштаб embedding cost у 'градусах'
                             std::vector<int>* out_matchN = nullptr,                    // (опц.) повертає GT->slot матчінг
                             bool no_amp = false)
    {
        // ---- Forward через спільний бекбон, збережемо h1/h2 для градієнтів ----
        // layer1
        vector<float> h1v(h1,0), h2v(h2,0);
        vector<float> z1(h1,0), z2(h2,0);
        for(int i=0;i<h1;i++){
            float acc=b1[i];
            const float* Wi=&W1[i*in];
            for(int j=0;j<in;j++) acc += Wi[j]*x[j];
            // GELU-lite
            z1[i]   = acc;
            h1v[i]  = acc*0.5f*(1.0f+tanhf(0.7978846f*(acc+0.044715f*acc*acc*acc)));
        }
        // layer2
        for(int i=0;i<h2;i++){
            float acc=b2[i];
            const float* Wi=&W2[i*h1];
            for(int j=0;j<h1;j++) acc += Wi[j]*h1v[j];
            z2[i]  = acc;
            h2v[i] = acc>0? acc: 0;
        }
        const int base = no_amp ? 3 : 4;
        const int perSlot = base + std::max(0, emb_dim);
        // head logits z (розмір out = perSlot*K)
        int Kexp = (perSlot>0? out/perSlot : 0);
        if(K<=0) K = Kexp;
        int usedOut = min(out, perSlot*K);
        vector<float> z(out,0);
        for(int i=0;i<out;i++){
            float acc=b3[i];
            const float* Wi=&W3[i*h2];
            for(int j=0;j<h2;j++) acc += Wi[j]*h2v[j];
            z[i]=acc;
        }
        auto sigmoid = [](float v){ return 1.0f/(1.0f+expf(-v)); };
        auto softplus = [](float v){ return log1pf(expf(v)); };
        struct Tmp { array<float,2> u; float s; float a; std::vector<float> emb; float u_rawnorm=1.0f; };
        
        // NOTE: pred is built only for slots that actually exist in the output tensor.
        // In some misconfigured runs (e.g. out < perSlot), Ksafe becomes 0 and
        // the old code would still iterate k=0..K-1 and crash on pred[k].
        vector<Tmp> pred; pred.reserve(std::max(0, K));

        auto off = [&](int k,int o){ return perSlot*k + o; };
        int Ksafe = (perSlot>0? usedOut/perSlot : 0);
        for(int k=0;k<Ksafe;k++){
            float ux=z[off(k,0)], uy=z[off(k,1)];
            float n = sqrtf(max(1e-12f, ux*ux+uy*uy)); float rawnorm=n; ux/=n; uy/=n;
            float s = sigmoid(z[off(k,2)]);
            float a = 1.0f;
            if(!no_amp) a = softplus(z[off(k,3)]);
            std::vector<float> embv;
            if(emb_dim>0){
                embv.resize(emb_dim);
                const int emb0 = base;
                // L2-нормалізуємо embedding, щоб cosine/InfoNCE було стабільним
                float nn=0.0f;
                for(int d=0; d<emb_dim; ++d){ float v=z[off(k, emb0+d)]; embv[d]=v; nn += v*v; }
                nn = sqrtf(std::max(1e-12f, nn));
                for(int d=0; d<emb_dim; ++d) embv[d] /= nn;
            }
            pred.push_back({{ux,uy}, s, a, embv, rawnorm});
        }
        int N = (int)u_gt.size();
        // Clamp K to what we can actually read from the network output.
        // This makes training robust to accidental out/slot shape mismatches.
        int Kuse = std::min(K, Ksafe);
        if(Kuse <= 0){
            if(out_matchN) out_matchN->assign(N, -1);
            return 0.0f;
        }
        K = Kuse;
        vector<float> a_gt(N, 1.0f);
        for(int i=0;i<N;i++) a_gt[i] = (float)(i<(int)a_gt_in.size()? a_gt_in[i] : 1.0f);

        // Вартість для greedy matching.
        // Якщо w_phys>0 і є геометрія мікрофонів, додаємо фізичний τ-термін
        // (той самий, що в основному фізичному лоссі), щоб матчінг
        // узгоджувався з повною втратою по всіх виходах.
        vector<int> usedK(K,0), usedN(N,0);
        struct Pair{int k,i; float c;};
        vector<Pair> pairs;
        for(int k=0;k<K;k++){
            for(int i=0;i<N;i++){
                float cosv = pred[k].u[0]*u_gt[i][0] + pred[k].u[1]*u_gt[i][1];
                cosv = max(-1.0f, min(1.0f, cosv));
                float ang_cost = 1.0f - cosv;
                float cost = w_ang*ang_cost;
                // інерція: штраф за зміну слоту для цього GT (фізика об'єктів у часі)
                if(prevSlotByGT && i < (int)prevSlotByGT->size()){
                    int pk = (*prevSlotByGT)[i];
                    if(pk >= 0 && pk != k){
                        float switch_pen = std::max(0.0f, std::min(1.0f, inertia_match)) * 15.0f;
                        cost += switch_pen;
                    }
                }
                // ідентичність: якщо є прототип embedding для GT, додаємо (1-dot) як 'вартість'
                if(prevEmbByGT && w_track_emb_cost > 0.0f && emb_dim > 0 && i < (int)prevEmbByGT->size()){
                    const auto& proto = (*prevEmbByGT)[i];
                    if((int)proto.size() == emb_dim && (int)pred[k].emb.size() == emb_dim){
                        float dot=0.0f;
                        for(int d=0; d<emb_dim; ++d) dot += pred[k].emb[d]*proto[d];
                        dot = std::max(-1.0f, std::min(1.0f, dot));
                        cost += w_track_emb_cost * track_emb_scale_deg * (1.0f - dot);
                    }
                }
                if(!no_amp){
                    float a_cost = fabsf(pred[k].a - (float)a_gt[i]);
                    cost += w_a*a_cost;
                }

                pairs.push_back({k,i,cost});
            }
        }
        vector<int> matchK(K,-1); vector<int> matchN(N,-1);
        if(g_optimal_match && K>0 && N>0){
            // Optimal (Hungarian) one-to-one assignment between slots and sources.
            // This makes the training gradient follow the globally best slot<->source
            // matching rather than a greedy one, which is the permutation-invariant
            // objective and directly targets the multi-source assignment bottleneck.
            const int m = std::max(K, N);
            const float BIG = 1e6f;
            // fill square cost from the pair costs (default BIG where a pair is absent)
            std::vector<std::vector<double>> C(m, std::vector<double>(m, BIG));
            for(const auto& p : pairs){
                if(p.k>=0 && p.k<K && p.i>=0 && p.i<N) C[p.k][p.i] = (double)p.c;
            }
            // padded rows/cols (dummy slots or dummy sources) cost 0 so they absorb
            // the surplus without affecting real assignments.
            for(int r=0;r<m;r++) for(int cc=0;cc<m;cc++)
                if(r>=K || cc>=N) C[r][cc] = 0.0;
            auto assign = hungarian_min_cost(C); // assign[r] = column for row r
            for(int k=0;k<K;k++){
                int i = (k<(int)assign.size()? assign[k] : -1);
                if(i>=0 && i<N && C[k][i] < (double)BIG*0.5){ matchK[k]=i; matchN[i]=k; }
            }
        } else {
            // Greedy assignment (original behaviour).
            sort(pairs.begin(), pairs.end(), [](const Pair& A, const Pair& B){ return A.c<B.c; });
            for(const auto& p: pairs){
                if(p.k<0||p.i<0) continue;
                if(usedK[p.k]||usedN[p.i]) continue;
                usedK[p.k]=usedN[p.i]=1; matchK[p.k]=p.i; matchN[p.i]=p.k;
            }
        }
        if(out_matchN) *out_matchN = matchN;

        // ---- Лосс + Градієнти на head (W3,b3) для всіх слотів ----
        auto huber = [](float e){ const float d=1.0f; return (fabsf(e)<=d)? 0.5f*e*e : d*(fabsf(e)-0.5f*d); };
        float L=0.0f;
        float loss_phys = 0.0f;
        // градієнти по z (той же розмір out)
        vector<float> dZ(out, 0.0f);
        // для coverage
        float sum_s = 0.0f;
        for(int k=0;k<K;k++){
            // цілі
            int i = matchK[k];
            // Calibrated-reliability target: for a matched slot, instead of a hard
            // y_s=1 we use exp(-angle_error/sigma), so the confidence learns to
            // PREDICT angular accuracy (a well-pointed slot -> high s, a poorly
            // pointed one -> low s). Unmatched slots keep target 0. Without the
            // flag, behaviour is the classic detection BCE (y_s in {0,1}).
            float y_s;
            if(i>=0){
                if(g_calib_conf){
                    float ux0=pred[k].u[0], uy0=pred[k].u[1];
                    float gx0=(float)u_gt[i][0], gy0=(float)u_gt[i][1];
                    float cv=ux0*gx0+uy0*gy0; cv=max(-1.0f,min(1.0f,cv));
                    float ang=acosf(cv)*180.0f/(float)M_PI;
                    y_s = expf(-ang/(float)g_calib_sigma);
                } else {
                    y_s = 1.0f;
                }
            } else {
                y_s = 0.0f;
            }
            // --- confidence BCE (soft target when calibrating) ---
            float s = pred[k].s;
            float wpos = (i>=0 ? (float)pos_w : 1.0f);
            L += w_s * ( -( y_s*logf(max(1e-6f,s)) + (1.0f-y_s)*logf(max(1e-6f,1.0f-s)) ) * (i>=0? wpos:1.0f) );
            dZ[off(k,2)] += w_s * (i>=0? wpos:1.0f) * (s - y_s); // dBCE/dlogit = (s - y)
            sum_s += s;
            // якщо немає матчу — інші терміни пропускаємо
            if(i<0) continue;
            // --- direction cosine loss: Ldir = 1 - dot(u, u_gt) ---
            float ux = pred[k].u[0], uy = pred[k].u[1];
            float ugx = (float)u_gt[i][0], ugy = (float)u_gt[i][1];
            float cosv = ux*ugx + uy*ugy; cosv = max(-1.0f, min(1.0f, cosv));
            float Ldir = (1.0f - cosv);
            L += w_ang * Ldir;
            // ∂L/∂u = -u_gt; exact backprop through u=z/||z|| is
            // (1/||z||)(I - u u^T)(-u_gt). The projection alone (used previously)
            // omitted the 1/||z|| factor; we restore it via the stored raw norm.
            float dUx = -(ugx) - (-(ux*ugx+uy*ugy))*ux; // (I - u u^T)*(-u_gt)
            float dUy = -(ugy) - (-(ux*ugx+uy*ugy))*uy;
            const float invn_d = 1.0f / std::max(pred[k].u_rawnorm, 1e-9f);
            dUx *= w_ang * invn_d; dUy *= w_ang * invn_d;
            dZ[off(k,0)] += dUx;
            dZ[off(k,1)] += dUy;
            // --- amplitude Huber on a=softplus(z) ---
            if(!no_amp){
                float a = pred[k].a;
                float tgt = (float)a_gt[i];
                float e = a - tgt;
                float dHuber;
                const float d=1.0f;
                if(fabsf(e)<=d){ L += w_a*0.5f*e*e; dHuber = e; }
                else { L += w_a*d*(fabsf(e)-0.5f*d); dHuber = d * (e>0? 1.0f : -1.0f); }
                float da_dz = 1.0f / (1.0f + expf(-z[off(k,3)])); // d softplus / dz = sigmoid
                dZ[off(k,3)] += w_a * dHuber * da_dz;
            }
        }

        // --- Локальний фізичний τ-PINN на matched-парах ---
        //
        // Для кожного matched-слоту k ↔ GT-джерела i:
        //   τ_ij^{pred}(u_k) = ((p_i - p_j) · u_k) / c
        //   τ_ij^{gt}        = або з taus_obs[i], або аналітично з u_gt[i].
        // L_phys акумулює 0.5 * sum_p (τ_ij^{pred} - τ_ij^{gt})^2 по всіх matched-парах.
        //
        if(w_phys > 0.0f && phys_mode != PhysMode::Off && mic_pos && c > 0.0 && K > 0 && N > 0){
            // NOTE ON SCALING (relative loss scaling, not float precision).
            // Delays are of order |dr|/c ~ 6e-4 s, so a residual written directly
            // in seconds produces gradients of order ~1e-9 w.r.t. the direction
            // vector -- many orders of magnitude below the O(1) gradient of the
            // supervised direction term. Summed with that O(1) gradient and passed
            // through the optimizer, the physical contribution produces no
            // measurable update under any reasonable weight (this is a relative-
            // scaling effect; 1e-9 is representable in float32, it is simply
            // negligible next to O(1)). In step19 this made the geometric term a
            // silent no-op: pinn_geom reproduced mlp_tanh. We therefore express the
            // delays in SAMPLES (tau * fs), which is exactly equivalent to scaling
            // w_phys by fs^2, lifting the term to an optimization-relevant range so
            // that w_phys actually controls its influence.
            const double tau_scale = (fs > 0.0 ? fs : 1.0);   // seconds -> samples
            // Δr для трьох пар мікрофонів (0-1, 0-2, 1-2)
            std::array<std::array<double,2>,3> dr;
            dr[0] = { (*mic_pos)[0][0] - (*mic_pos)[1][0],
                      (*mic_pos)[0][1] - (*mic_pos)[1][1] };
            dr[1] = { (*mic_pos)[0][0] - (*mic_pos)[2][0],
                      (*mic_pos)[0][1] - (*mic_pos)[2][1] };
            dr[2] = { (*mic_pos)[1][0] - (*mic_pos)[2][0],
                      (*mic_pos)[1][1] - (*mic_pos)[2][1] };

            for(int k=0;k<K;k++){
                int i = matchK[k];
                if(i<0) continue; // тільки matched-слоти

                // GT τ для цього джерела (у семплах)
                double tau_gt[3] = {0.0, 0.0, 0.0};
                if(taus_obs){
                    const std::array<double,3>* tau_arr = taus_obs;
                    const auto& t = tau_arr[i];
                    tau_gt[0] = t[0] * tau_scale;
                    tau_gt[1] = t[1] * tau_scale;
                    tau_gt[2] = t[2] * tau_scale;
                } else {
                    // fallback: аналітично з u_gt[i] та геометрії
                    double ugx = (double)u_gt[i][0];
                    double ugy = (double)u_gt[i][1];
                    for(int p=0;p<3;p++){
                        double dx = dr[p][0];
                        double dy = dr[p][1];
                        tau_gt[p] = (dx*ugx + dy*ugy) / c * tau_scale;
                    }
                }

                float ux = pred[k].u[0];
                float uy = pred[k].u[1];

                // τ^{pred} для трьох пар (у семплах)
                double tau_pred[3];
                for(int p=0;p<3;p++){
                    double dx = dr[p][0];
                    double dy = dr[p][1];
                    tau_pred[p] = (dx*ux + dy*uy) / c * tau_scale;
                }

                // помилка та внесок у фізичний лосс
                double e0 = tau_pred[0] - tau_gt[0];
                double e1 = tau_pred[1] - tau_gt[1];
                double e2 = tau_pred[2] - tau_gt[2];

                double Lsrc = 0.5 * (e0*e0 + e1*e1 + e2*e2);
                loss_phys += (float)Lsrc;

                // градієнт по u_k (з урахуванням w_phys та того самого масштабу)
                double gUx_d = (e0*dr[0][0] + e1*dr[1][0] + e2*dr[2][0]) / c * tau_scale;
                double gUy_d = (e0*dr[0][1] + e1*dr[1][1] + e2*dr[2][1]) / c * tau_scale;

                float gUx = (float)(w_phys * gUx_d);
                float gUy = (float)(w_phys * gUy_d);

                // Backprop through u = z/||z||: exact Jacobian is (1/||z||)(I - u u^T).
                // The projection (I - u u^T) removes the radial component; the 1/||z||
                // factor was previously omitted (an unjustified "near unit norm"
                // approximation). We divide by the stored raw norm to make it exact.
                float dot_uu = ux*gUx + uy*gUy;
                float projUx = gUx - dot_uu * ux;
                float projUy = gUy - dot_uu * uy;
                const float invn_g = 1.0f / std::max(pred[k].u_rawnorm, 1e-9f);
                dZ[off(k,0)] += projUx * invn_g;
                dZ[off(k,1)] += projUy * invn_g;
            }
        }

        // --- Phase physics (mixture): відтворюємо комплексний крос-спектр як суму K джерел ---
        //
        // Модель суміші:
        //    X̂_p(f) = Σ_k w_k * exp(-j 2π f τ_p(u_k)),
        // де w_k = s_k * a_k (або s_k якщо no_amp).
        //
        // Мінімізуємо L = 0.5 * Σ_{p,b} ||X̂_p(b) - X_obs_p(b)||^2.
        // Це коректно для multi-source, на відміну від “фази одного джерела проти фази суміші”.
        //
        if(w_phase > 0.0f && (phys_mode == PhysMode::Phase || phys_mode == PhysMode::Both) &&
           mic_pos && c > 0.0 && feat_bins > 0 && nfft > 0 && fs > 0.0)
        {
            // Δr для трьох пар мікрофонів (0-1, 0-2, 1-2)
            std::array<std::array<double,2>,3> dr;
            dr[0] = { (*mic_pos)[0][0] - (*mic_pos)[1][0], (*mic_pos)[0][1] - (*mic_pos)[1][1] };
            dr[1] = { (*mic_pos)[0][0] - (*mic_pos)[2][0], (*mic_pos)[0][1] - (*mic_pos)[2][1] };
            dr[2] = { (*mic_pos)[1][0] - (*mic_pos)[2][0], (*mic_pos)[1][1] - (*mic_pos)[2][1] };
        
            // precompute per-slot weights w_k and (cos,sin) per pair/bin
            std::vector<float> wk(K, 0.0f);
            for(int k=0;k<K;k++){
                wk[k] = pred[k].s * (no_amp ? 1.0f : pred[k].a);
            }
        
            double Lmix = 0.0;
            // gradients to u_k (in tangent space) and to wk via s/a logits
            std::vector<float> gUx(K,0.0f), gUy(K,0.0f), gWk(K,0.0f);
        
            for(int p=0; p<3; ++p){
                const double dx = dr[p][0];
                const double dy = dr[p][1];
        
                // Feature layout: local index q (0..feat_bins-1) corresponds to
                // physical FFT bin (q+1), because feature extraction runs b=1..maxBin.
                // The predicted phase must therefore use fft_bin = q+1, and the
                // observation at the SAME local index q. Previously the loop used b
                // for both, which shifted observation vs predicted by one bin and
                // skipped the first physical bin.
                for(int q=0; q<feat_bins; ++q){
                    const int idx0 = (p*feat_bins + q)*2;
                    if(idx0+1 >= (int)x.size()) break;
                    const float xre = x[idx0+0];
                    const float xim = x[idx0+1];
        
                    const int fft_bin = q + 1;
                    const double f = (double)fft_bin * (fs / (double)nfft);
                    // predicted mixture
                    double hre=0.0, him=0.0;
                    std::vector<float> cphi(K), sphi(K);
                    std::vector<float> dtau(K);
                    for(int k=0;k<K;k++){
                        const float ux = pred[k].u[0];
                        const float uy = pred[k].u[1];
                        const double tau = (dx*(double)ux + dy*(double)uy) / c;
                        const double phi = -2.0 * PI * f * tau;
                        const float cp = (float)cos(phi);
                        const float sp = (float)sin(phi);
                        cphi[k]=cp; sphi[k]=sp;
                        // derivative factors wrt tau for re/im
                        dtau[k] = (float)(2.0 * PI * f);
                        hre += (double)wk[k] * (double)cp;
                        him += (double)wk[k] * (double)sp;
                    }
        
                    // PHAT-whitened (phase-only) residual, motivated by GCC-PHAT:
                    // both the predicted mixture and the observed cross-spectrum are
                    // normalized to unit magnitude, so the loss compares ONLY phase
                    // and every bin contributes equally, instead of being dominated
                    // by the few high-energy (tonal) bins whose magnitude the model
                    // cannot control. This is the frequency-domain analogue of the
                    // PHAT weighting G/|G| used by the GCC-PHAT baseline.
                    double er, ei;
                    // effective observation (whitened or raw) and its backprop scale
                    double obs_re=(double)xre, obs_im=(double)xim;
                    // magnitude of predicted mixture and its inverse (for whitening)
                    const double hmag = sqrt(hre*hre + him*him) + 1e-9;
                    const double inv_hmag = 1.0 / hmag;
                    double hn_re = hre, hn_im = him;         // (whitened) predicted
                    if(g_phase_phat){
                        const double omag = sqrt(obs_re*obs_re + obs_im*obs_im) + 1e-9;
                        obs_re /= omag; obs_im /= omag;      // unit-magnitude observation
                        hn_re = hre * inv_hmag;              // unit-magnitude prediction
                        hn_im = him * inv_hmag;
                    }
                    er = hn_re - obs_re;
                    ei = hn_im - obs_im;
                    Lmix += 0.5 * (er*er + ei*ei);
        
                    // backprop to each slot
                    for(int k=0;k<K;k++){
                        const float cp = cphi[k];
                        const float sp = sphi[k];
                        const float w  = wk[k];
                        const float k2 = dtau[k]; // = 2π f
        
                        // d(hre)/dw_k = cos(phi), d(him)/dw_k = sin(phi)
                        // d(hre)/dtau = w*(2π f)*sin(phi), d(him)/dtau = -w*(2π f)*cos(phi)
                        double dhre_dw = (double)cp,  dhim_dw = (double)sp;
                        double dhre_dtau = (double)w*(double)k2*(double)sp;
                        double dhim_dtau = -(double)w*(double)k2*(double)cp;
        
                        double dL_dw, dL_dtau;
                        if(g_phase_phat){
                            // L = 0.5||h/|h| - obs||^2 ; dL/dh = (I - ĥĥ^T)/|h| * (ĥ - obs)
                            // With ĥ=(hn_re,hn_im): dL/dh = ( (ĥ-obs) - (ĥ·(ĥ-obs))ĥ ) / |h|
                            const double dot = hn_re*er + hn_im*ei;
                            const double g_hre = (er - dot*hn_re) * inv_hmag;
                            const double g_him = (ei - dot*hn_im) * inv_hmag;
                            dL_dw   = g_hre*dhre_dw   + g_him*dhim_dw;
                            dL_dtau = g_hre*dhre_dtau + g_him*dhim_dtau;
                        } else {
                            // raw complex residual: dL/dh = (er, ei)
                            dL_dw   = er*dhre_dw   + ei*dhim_dw;
                            dL_dtau = er*dhre_dtau + ei*dhim_dtau;
                        }
                        gWk[k] += (float)dL_dw;
                        gUx[k] += (float)(dL_dtau * (dx / c));
                        gUy[k] += (float)(dL_dtau * (dy / c));
                    }
                }
            }
        
            if(Lmix > 0.0){
                L += w_phase * (float)Lmix;
        
                // grad to directions (project to tangent of unit circle)
                for(int k=0;k<K;k++){
                    float ux = pred[k].u[0], uy = pred[k].u[1];
                    float gx = w_phase * gUx[k];
                    float gy = w_phase * gUy[k];
                    float dot_uu = ux*gx + uy*gy;
                    float projUx = gx - dot_uu * ux;
                    float projUy = gy - dot_uu * uy;
                    const float invn_p = 1.0f / std::max(pred[k].u_rawnorm, 1e-9f);
                    dZ[off(k,0)] += projUx * invn_p;
                    dZ[off(k,1)] += projUy * invn_p;
                }
        
                // grad to weights via s/a
                for(int k=0;k<K;k++){
                    const float dL_dwk = w_phase * gWk[k];
                    const float sk = pred[k].s;
                    const float ds_dz = sk*(1.0f-sk);
                    const float ak = (no_amp ? 1.0f : pred[k].a);
                    dZ[off(k,2)] += dL_dwk * ak * ds_dz;
                    if(!no_amp){
                        const float da_dz = 1.0f / (1.0f + expf(-z[off(k,3)])); // sigmoid for softplus'
                        dZ[off(k,3)] += dL_dwk * sk * da_dz;
                    }
                }
            }
        }


        // --- Амплітуда/attenuation physics (простий енергетичний зв'язок) ---
        // Пояснюємо сумарну енергію спектру сумою (s_k * a_k). Це не потребує знання
        // окремих джерел і працює з «загального поля».
        if(w_att > 0.0f){
            // Оцінимо спостережувану енергію з self-спектрів, якщо вони є (additionalInputs => feat_pairs>=6).
            float Pobs = 0.0f;
            if(feat_pairs >= 6 && feat_bins > 0){
                for(int m=0;m<3;m++){
                    const int p = 3+m; // self spectra
                    double acc=0.0;
                    for(int b=1;b<feat_bins;b++){
                        const int idx0 = (p*feat_bins + b)*2;
                        if(idx0+1 >= (int)x.size()) break;
                        const float re=x[idx0+0], im=x[idx0+1];
                        acc += (double)re*re + (double)im*im;
                    }
                    Pobs += (float)acc;
                }
                Pobs = sqrtf(std::max(0.0f, Pobs)) / (float)feat_bins;
            }

            float Phat = 0.0f;
            for(int k=0;k<K;k++){
                Phat += pred[k].s * (no_amp ? 1.0f : pred[k].a);
            }
            const float eP = (Phat - Pobs);
            L += w_att * 0.5f * eP * eP;
            // grad to s and a
            for(int k=0;k<K;k++){
                const float sk = pred[k].s;
                const float ds_dz = sk*(1.0f-sk);
                const float ak = (no_amp ? 1.0f : pred[k].a);
                dZ[off(k,2)] += w_att * eP * ak * ds_dz;
                if(!no_amp){
                    const float da_dz = 1.0f / (1.0f + expf(-z[off(k,3)]));
                    dZ[off(k,3)] += w_att * eP * sk * da_dz;
                }
            }
        }

        // --- Embedding: простий contrastive терм (cosine to previous prototype) ---
        if(emb_dim > 0 && w_contrast > 0.0f){
            const int emb0 = base;
            // 1) temporal/identity: тягнемо embedding matched слоту до його прототипу (prevEmbByGT[i])
            if(prevEmbByGT){
                for(int k=0;k<K;k++){
                    const int i = matchK[k];
                    if(i<0) continue;
                    if(i >= (int)prevEmbByGT->size()) continue;
                    const auto& proto = (*prevEmbByGT)[i];
                    if((int)proto.size() != emb_dim) continue;
                    float dot=0.0f;
                    for(int d=0; d<emb_dim; ++d) dot += pred[k].emb[d] * proto[d];
                    const float Lc = (1.0f - dot);
                    L += w_contrast * Lc;
                    for(int d=0; d<emb_dim; ++d){
                        // наближено: градієнт на нормалізований emb
                        dZ[off(k, emb0+d)] += w_contrast * (-proto[d]);
                    }
                }
            }
            // 2) within-frame repulsion: не дозволяємо різним джерелам мати однаковий embedding
            for(int k=0;k<K;k++) for(int j=k+1;j<K;j++){
                if(matchK[k] < 0 || matchK[j] < 0) continue;
                float dot=0.0f;
                for(int d=0; d<emb_dim; ++d) dot += pred[k].emb[d] * pred[j].emb[d];
                if(dot > 0.0f){
                    L += (w_contrast * 0.05f) * dot;
                    for(int d=0; d<emb_dim; ++d){
                        dZ[off(k, emb0+d)] += (w_contrast * 0.05f) * pred[j].emb[d];
                        dZ[off(j, emb0+d)] += (w_contrast * 0.05f) * pred[k].emb[d];
                    }
                }
            }
        }

        // --- coverage: (sum s - min(N,K))^2 ---
        float target_sum = (float)std::min(N, K);
        float cov_err = (sum_s - target_sum);
        L += w_cov * cov_err * cov_err;
        if(K>0){
            float d_common = 2.0f * w_cov * cov_err;
            for(int k=0;k<K;k++){
                float s = pred[k].s;
                float ds_dz = s*(1.0f - s); // sigmoid'
                dZ[off(k,2)] += d_common * ds_dz;
            }
        }

        // --- rank-hinge: для matched k*, сдвигаємо s_k* вище за UNMATCHED на margin m_rank
        // L_rank = sum_{k*:matched} sum_{j:unmatched} max(0, m_rank - (s_{k*} - s_j))
        // (inner sum runs over UNMATCHED slots only, not all j!=k;
        //  ranking matched-vs-matched was ill-posed and is removed here.)
        if(w_rank>0.0f && m_rank>0.0f){
            for(int k=0;k<K;k++){
                int i = matchK[k];
                if(i<0) continue; // лише для matched
                float sk = pred[k].s;
                for(int j=0;j<K;j++){
                    if(j==k) continue;
                    if(matchK[j] >= 0) continue; // skip matched j (rank only vs unmatched)
                    float sj = pred[j].s;
                    float m = m_rank - (sk - sj);
                    if(m > 0.0f){
                        L += w_rank * m;
                        // ∂/∂sk = -1, ∂/∂sj = +1 → на логіти через ds/dz
                        float dsk_dz = sk*(1.0f - sk);
                        float dsj_dz = sj*(1.0f - sj);
                        dZ[off(k,2)] += w_rank * (-1.0f) * dsk_dz;
                        dZ[off(j,2)] += w_rank * (+1.0f) * dsj_dz;
                    }
                }
            }
        }

        // (Removed) A previous inter-slot repulsion penalty added w_rep*(cos-cos5deg)
        // to the scalar loss but contributed no gradient to dZ, so it only changed
        // the printed loss value without affecting training. It is dropped here to
        // avoid a dead (gradient-less) regularizer; w_rep is unused.
        (void)w_rep;

        // === Backprop у всі шари ==========================================
        // 1) Голови W3/b3
        vector<float> gW3(W3.size(),0), gB3(b3.size(),0);
        for(int i=0;i<usedOut;i++){
            float gi = dZ[i];
            gB3[i] += gi;
            for(int j=0;j<h2;j++) gW3[i*h2+j] += gi * h2v[j];
        }
        // 2) Градієнт на h2 (до ReLU)
        vector<float> gh2(h2,0.0f);
        for(int i=0;i<usedOut;i++){
            float gi = dZ[i];
            const float* Wi=&W3[i*h2];
            for(int j=0;j<h2;j++) gh2[j] += gi * Wi[j];
        }
        // ReLU'
        for(int i=0;i<h2;i++){ gh2[i] *= (z2[i] > 0 ? 1.f : 0.f); }
        // 3) Градієнти W2/b2 і далі на h1
        vector<float> gW2(W2.size(),0.0f), gB2(b2.size(),0.0f);
        for(int i=0;i<h2;i++){
            gB2[i] += gh2[i];
            const int base=i*h1;
            for(int j=0;j<h1;j++) gW2[base+j] += gh2[i]*h1v[j];
        }
        vector<float> gh1(h1,0.0f);
        for(int i=0;i<h2;i++){
            const int base=i*h1;
            for(int j=0;j<h1;j++) gh1[j] += gh2[i]*W2[base+j];
        }
        // GELU-lite derivative for layer1
        auto dgelu = [](float x){
            // y = 0.5*x*(1+tanh(a*(x + b*x^3))), a=0.7978846, b=0.044715
            const float a=0.7978846f, b=0.044715f;
            float t = a*(x + b*x*x*x);
            float th = tanhf(t);
            float sech2 = 1.0f - th*th;
            float dt_dx = a*(1.0f + 3.0f*b*x*x);
            return 0.5f*(1.0f+th) + 0.5f*x*sech2*dt_dx;
        };
        for(int i=0;i<h1;i++){
            gh1[i] *= dgelu(z1[i]);
        }
        // 4) Градієнти W1/b1
        vector<float> gW1(W1.size(),0.0f), gB1(b1.size(),0.0f);
        for(int i=0;i<h1;i++){
            gB1[i] += gh1[i];
            const int base=i*in;
            for(int j=0;j<in;j++) gW1[base+j] += gh1[i]*x[j];
        }
        // === Adam updates для всіх шарів ===================================
        float beta1=0.9f,beta2=0.999f,eps=1e-8f;
        (void)step; // bias-correction uses the model-global monotonic timestep
        const int t_adam = (int)(++adam_t);
        adam_update(W3,b3,gW3,gB3,mW3,vW3,mB3,vB3, lr, beta1,beta2,eps, t_adam);
        adam_update(W2,b2,gW2,gB2,mW2,vW2,mB2,vB2, lr, beta1,beta2,eps, t_adam);
        adam_update(W1,b1,gW1,gB1,mW1,vW1,mB1,vB1, lr, beta1,beta2,eps, t_adam);

        // якщо ми щось порахували у фізичному термі — додамо його до загальної втрати
        if (w_phys > 0.0f && loss_phys > 0.0f){
            L += w_phys * loss_phys;
        }

        return L;
    }

    void save(const string& path){
        ofstream f(path);
        auto dump=[&](const vector<float>& v){ f<<v.size()<<"\n"; for(float x:v) f<<setprecision(9)<<x<<"\n"; };
        f<<in<<" "<<h1<<" "<<h2<<" "<<out<<"\n";
        dump(W1); dump(b1); dump(W2); dump(b2); dump(W3); dump(b3);
    }
};

// ---------- Continuous Thinking Machine (CTM): ODE-like iterative state with BPTT, Adam ----------
struct CTM {
    int in, h, out, T;         // out=2
    float dt;                  // step size
    // Params: s_{t+1} = s_t + dt * tanh( A s_t + B x + b ),  y = norm(Wo s_T)
    vector<float> A, B, b, Wo, bo;
    // Adam states
    vector<float> mA,vA, mB,vB, mBia,vBia, mWo,vWo, mBo,vBo;
    CTM(int in_, int h_, int T_, int out_=2): in(in_),h(h_),out(out_),T(max(1,T_)) {
        dt = 1.0f / (float)T;
        RNG rng(456);
        auto rnd=[&](){ return (float)(rng.norm()*0.02); };
        A.assign(h*h,0); B.assign(h*in,0); b.assign(h,0);
        Wo.assign(out*h,0); bo.assign(out,0);
        for(auto& w:A) w=rnd();
        for(auto& w:B) w=rnd();
        for(auto& w:Wo) w=rnd();
        mA.assign(A.size(),0); vA.assign(A.size(),0);
        mB.assign(B.size(),0); vB.assign(B.size(),0);
        mBia.assign(b.size(),0); vBia.assign(b.size(),0);
        mWo.assign(Wo.size(),0); vWo.assign(Wo.size(),0);
        mBo.assign(bo.size(),0); vBo.assign(bo.size(),0);
    }
    static inline float tanh_f(float x){ return std::tanh(x); }
    static inline float dtanh_f(float y){ return 1.0f - y*y; } // y = tanh(z)

    array<float,2> forward(const vector<float>& x,
                           vector<float>* last_s=nullptr,
                           vector<float>* cache_act=nullptr,
                           vector<float>* cache_s_seq=nullptr) const {
        vector<float> s(h,0.0f);
        vector<float> act; act.reserve((size_t)T*h);
        vector<float> sseq; sseq.reserve((size_t)(T+1)*h);
        sseq.insert(sseq.end(), s.begin(), s.end());
        // unroll
        for(int t=0;t<T;t++){
            // z = A s + B x + b
            vector<float> z(h,0.0f);
            for(int i=0;i<h;i++){
                double acc = b[i];
                const float* Ai = &A[i*h];
                for(int j=0;j<h;j++) acc += Ai[j]*s[j];
                const float* Bi = &B[i*in];
                for(int j=0;j<in;j++) acc += Bi[j]*x[j];
                float a = tanh_f((float)acc);
                z[i] = a;
            }
            // s <- s + dt * z
            for(int i=0;i<h;i++){ s[i] = s[i] + dt*z[i]; }
            if(cache_act) act.insert(act.end(), z.begin(), z.end());
            if(cache_s_seq) sseq.insert(sseq.end(), s.begin(), s.end());
        }
        // y = Wo s + bo -> normalize to unit
        array<float,2> y;
        for(int i=0;i<2;i++){
            double acc = bo[i];
            const float* w = &Wo[i*h];
            for(int j=0;j<h;j++) acc += w[j]*s[j];
            y[i]=(float)acc;
        }
        float n = hypot(y[0], y[1]); if(n<1e-9f){ y={1.0f,0.0f}; } else { y[0]/=n; y[1]/=n; }
        if(last_s) *last_s = move(s);
        if(cache_act) *cache_act = move(act);
        if(cache_s_seq) *cache_s_seq = move(sseq);
        return y;
    }

    void adam_update(vector<float>& W, vector<float>& gW, vector<float>& mW, vector<float>& vW,
                     float lr, float beta1, float beta2, float eps, int t){
        float b1t = 1.0f - pow(beta1, t);
        float b2t = 1.0f - pow(beta2, t);
        for(size_t i=0;i<W.size();++i){
            mW[i] = beta1*mW[i] + (1.0f-beta1)*gW[i];
            vW[i] = beta2*vW[i] + (1.0f-beta2)*gW[i]*gW[i];
            float mhat = mW[i]/b1t, vhat = vW[i]/b2t;
            W[i] -= lr * mhat/(sqrt(vhat)+eps);
        }
    }

    float backward(const vector<float>& x, const array<float,2>& ytrue, float lr, int step_t){
        // forward with caches
        vector<float> sT, act, sseq;
        auto y = forward(x, &sT, &act, &sseq);
        // loss: same as in MLP
        float lambda=0.5f;
        float e0 = y[0]-ytrue[0], e1 = y[1]-ytrue[1];
        float mse = e0*e0 + e1*e1;
        float cosv = (y[0]*ytrue[0] + y[1]*ytrue[1]);
        cosv = max(-1.0f, min(1.0f, cosv));
        float loss = mse + lambda*(1.0f - cosv);
        // dL/dy with normalization projection (same trick as MLP)
        float d0 = 2*e0 - lambda*(ytrue[0] - cosv*y[0]);
        float d1 = 2*e1 - lambda*(ytrue[1] - cosv*y[1]);
        float yy = y[0]*d0 + y[1]*d1;
        float g0 = d0 - yy*y[0];
        float g1 = d1 - yy*y[1];

        // grads containers
        vector<float> gWo(Wo.size(),0), gBo(bo.size(),0);
        vector<float> gA(A.size(),0), gB(B.size(),0), gBia(b.size(),0);

        // output head grads
        gBo[0]+=g0; gBo[1]+=g1;
        for(int j=0;j<h;j++){
            gWo[0*h+j]+=g0*sT[j];
            gWo[1*h+j]+=g1*sT[j];
        }
        // backprop to sT
        vector<float> g_s(h,0.0f);
        for(int j=0;j<h;j++){
            g_s[j] += g0*Wo[0*h+j] + g1*Wo[1*h+j];
        }

        // BPTT through T steps: s_{t+1} = s_t + dt * a_t, a_t = tanh(z_t)
        // We stored s sequence (size (T+1)*h) and activations a_t (size T*h).
        for(int t=T-1;t>=0;--t){
            const float* s_t = &sseq[t*h];
            const float* a_t = &act[t*h];
            // s_t contribution from residual: dL/ds_t += dL/ds_{t+1} * 1
            vector<float> g_s_prev = g_s; // start with identity path
            // plus chain from a_t: s_{t+1} = s_t + dt*a_t -> dL/d a_t += dt * g_s
            vector<float> g_a(h,0.0f);
            for(int i=0;i<h;i++) g_a[i] = dt * g_s[i];
            // a_t = tanh(z_t), z_t = A s_t + B x + b
            // dL/d z_t = g_a * (1 - a_t^2)
            vector<float> g_z(h,0.0f);
            for(int i=0;i<h;i++) g_z[i] = g_a[i]*dtanh_f(a_t[i]);
            // grads for A,B,b
            for(int i=0;i<h;i++){
                gBia[i]+=g_z[i];
                const float* Ai = &A[i*h];
                float* gAi = &gA[i*h];
                for(int j=0;j<h;j++){
                    gAi[j] += g_z[i]*s_t[j];
                    g_s_prev[j] += g_z[i]*Ai[j]; // back to s_t through A
                }
                const float* Bi = &B[i*in];
                float* gBi = &gB[i*in];
                for(int j=0;j<in;j++) gBi[j] += g_z[i]*x[j];
            }
            // move to previous step
            g_s.swap(g_s_prev);
        }

        // Adam updates (per-sample like MLP)
        float beta1=0.9f,beta2=0.999f,eps=1e-8f;
        adam_update(Wo, gWo, mWo, vWo, lr, beta1,beta2,eps, step_t);
        adam_update(bo, gBo, mBo, vBo, lr, beta1,beta2,eps, step_t);
        adam_update(A,  gA,  mA,  vA,  lr, beta1,beta2,eps, step_t);
        adam_update(B,  gB,  mB,  vB,  lr, beta1,beta2,eps, step_t);
        adam_update(b,  gBia,mBia,vBia,lr, beta1,beta2,eps, step_t);
        return loss;
    }
};


// ---------- Synthesizer ----------
struct SynthConf{
    double fs=48000.0;
    int nfft=1024;
    int nsamp=1024; // per sample (frame)
    double c=343.0;
    double d=0.2;   // side distance between mics
    double snr_db=10.0;
    double f0=1000.0; // center tone; we also allow multi-tone/noise mix
    bool use_noise=true;

    // Article-strength stress model: simple synthetic reverberation.
    // A value of 0 gives the original anechoic generator.
    int    reverb_echoes = 0;
    double reverb_decay = 0.35;
    double reverb_delay_min_ms = 1.0;
    double reverb_delay_max_ms = 8.0;
    // Image-source room reverberation (realistic RIR).
    bool   use_rir = false;      // enable image-source room model
    double room_lx = 6.0, room_ly = 5.0, room_lz = 3.0; // room dimensions (m)
    double rir_rt60 = 0.3;       // nominal target RT60 (s); sets wall reflection coefficient
    int    rir_order = 6;        // image-lattice extent per axis
    double src_dist = 2.0;       // source distance from array center (m)
    double array_z = 1.5;        // array height (m)
    bool   rir_steady_state = true; // full-tail stationary block filtering (default)
    int    rir_az_bins = 720;    // RIR cache quantization; 720 => <=0.25 deg error
};
struct Sample {
    // signals at 3 mics
    // GT як список напрямків (підтримує multi-target). Сила (a_gt) — опційно.
    vector<array<double,2>> u_gt; // істинні напрямки (ux,uy) для всіх джерел
    vector<double> a_gt;          // сила джерела (лог- або лінійна; тут — лінійна за замовч.)
    vector<vector<double>> sig;   // 3 x nsamp
    Features feat;                 // ознаки (крос-спектри)
    // істинні фізичні дані, які ми знаємо під час синтезу
    // 1) істинні τ для пар (0,1), (0,2), (1,2) ДЛЯ КОЖНОГО джерела.
    //    Розмір вектора = кількість GT-джерел у sm.u_gt.
    std::vector<std::array<double,3>> true_taus;
    // 2) істинні фазові різниці по всіх бінах і по всіх трьох парах.
    // зберігаємо у вигляді: [pair0_bin0, pair0_bin1, ..., pair1_bin0, ..., pair2_bin(last)]
    // розмір = 3 * maxBin
    std::vector<float> true_phases;
};

// Multi-head output layout:
//   base = (ux,uy,s,a) or (ux,uy,s) if --no_amp.
//   optionally append embedding (emb_dim floats) per slot.
static inline int slot_out_dim(bool no_amp, int emb_dim){
    const int base = no_amp ? 3 : 4;
    return base + std::max(0, emb_dim);
}

// ------------------------------------------------------------
// Hungarian assignment (O(n^3)) for square cost matrices.
// Returns assignment a[j] = i meaning row i assigned to column j.
// We use it for temporal slot-to-track association with inertia.
// ------------------------------------------------------------
static std::vector<int> hungarian_min_cost(const std::vector<std::vector<double>>& cost){
    const int n = (int)cost.size();
    if(n==0) return {};
    for(int i=0;i<n;i++) if((int)cost[i].size()!=n) throw std::runtime_error("hungarian_min_cost: non-square");
    // Implementation based on potentials (u,v) and p/way arrays (1-indexed).
    std::vector<double> u(n+1,0), v(n+1,0);
    std::vector<int> p(n+1,0), way(n+1,0);
    for(int i=1;i<=n;i++){
        p[0]=i;
        int j0=0;
        std::vector<double> minv(n+1, 1e100);
        std::vector<char> used(n+1, false);
        do{
            used[j0]=true;
            int i0=p[j0];
            double delta=1e100;
            int j1=0;
            for(int j=1;j<=n;j++) if(!used[j]){
                double cur = cost[i0-1][j-1] - u[i0] - v[j];
                if(cur < minv[j]){ minv[j]=cur; way[j]=j0; }
                if(minv[j] < delta){ delta=minv[j]; j1=j; }
            }
            for(int j=0;j<=n;j++){
                if(used[j]){ u[p[j]] += delta; v[j] -= delta; }
                else minv[j] -= delta;
            }
            j0=j1;
        } while(p[j0]!=0);
        // augmenting
        do{
            int j1 = way[j0];
            p[j0]=p[j1];
            j0=j1;
        } while(j0!=0);
    }
    // p[j] = assigned row for column j
    std::vector<int> a(n, -1);
    for(int j=1;j<=n;j++) a[j-1]=p[j]-1;
    return a;
}

vector<double> gen_source_signal(int N, double fs, RNG& rng, double f0){
    vector<double> x(N, 0.0);
    switch(g_sig_mode){
        case SigMode::Tone: {
            // Narrowband sine + light noise (the SRP-ideal baseline case).
            double ph=0, dph=2*PI*f0/fs;
            for(int i=0;i<N;i++){ double t=sin(ph); ph+=dph; if(ph>2*PI) ph-=2*PI;
                x[i]=0.7*t + 0.2*rng.norm(); }
        } break;
        case SigMode::Harmonic: {
            // Fundamental + a few harmonics with random amplitudes/phases: a
            // structured wideband source (rich cross-spectral phase structure).
            const int H=4; double amp[8], phs[8], dph[8];
            for(int h=0; h<H; ++h){ amp[h]=1.0/(h+1)*(0.6+0.8*rng.uni());
                phs[h]=rng.uni()*2*PI; dph[h]=2*PI*f0*(h+1)/fs; }
            for(int i=0;i<N;i++){ double v=0; for(int h=0;h<H;h++){ v+=amp[h]*sin(phs[h]); phs[h]+=dph[h]; }
                x[i]=0.6*v + 0.15*rng.norm(); }
        } break;
        case SigMode::Broadband: {
            // Band-limited noise centred on f0. We start from white noise and apply
            // a 2nd-order resonant band-pass (biquad) tuned to f0 with a moderate Q,
            // so the spectrum is a genuine band around f0 rather than a high-pass.
            for(int i=0;i<N;i++) x[i]=rng.norm();
            const double w0 = 2.0*PI*f0/fs;
            const double Q  = 2.0;                 // bandwidth ~ f0/Q around f0
            const double alpha = std::sin(w0)/(2.0*Q);
            const double cw = std::cos(w0);
            // RBJ band-pass (constant skirt gain) coefficients
            double b0 =  alpha, b1 = 0.0, b2 = -alpha;
            double a0 =  1.0+alpha, a1 = -2.0*cw, a2 = 1.0-alpha;
            b0/=a0; b1/=a0; b2/=a0; a1/=a0; a2/=a0;
            double x1=0,x2=0,y1=0,y2=0;
            for(int i=0;i<N;i++){
                double xn=x[i];
                double yn = b0*xn + b1*x1 + b2*x2 - a1*y1 - a2*y2;
                x2=x1; x1=xn; y2=y1; y1=yn;
                x[i]=yn;
            }
        } break;
        case SigMode::Noisy: {
            // Tone deeply buried in noise (very low per-sample SNR).
            double ph=0, dph=2*PI*f0/fs;
            for(int i=0;i<N;i++){ double t=sin(ph); ph+=dph; if(ph>2*PI) ph-=2*PI;
                x[i]=0.25*t + 1.0*rng.norm(); }
        } break;
    }
    // light taper
    for(int i=0;i<N;i++){ double w=0.5*(1 - cos(2*PI*(i+1)/(N+1))); x[i]*=w; }
    return x;
}

// Very small reverberation stress model for article experiments.
// It adds delayed and attenuated copies of the already mixed microphone signals.
// This is not a full room image-source model; it is a controlled robustness test
// that introduces multipath peaks into GCC/cross-spectral representations.
static void apply_simple_reverb(vector<vector<double>>& sig, const SynthConf& S, RNG& rng){
    if(S.reverb_echoes <= 0 || sig.empty() || sig[0].empty()) return;
    const int M = (int)sig.size();
    const int N = (int)sig[0].size();
    vector<vector<double>> dry = sig;
    int dmin = max(1, (int)llround(S.reverb_delay_min_ms * 1e-3 * S.fs));
    int dmax = max(dmin, (int)llround(S.reverb_delay_max_ms * 1e-3 * S.fs));
    dmax = min(dmax, max(1, N-1));
    for(int e=0; e<S.reverb_echoes; ++e){
        int baseDelay = rng.randint(dmin, dmax);
        double gain = S.reverb_decay * pow(0.65, e);
        for(int m=0; m<M; ++m){
            int jitter = rng.randint(-2, 2);
            int delay = max(1, min(N-1, baseDelay + jitter));
            for(int n=delay; n<N; ++n){
                sig[m][n] += gain * dry[m][n-delay];
            }
        }
    }
}

Sample synth_one(const MicGeom& geom, const SynthConf& S, const FeatConf& F, RNG& rng){
    int N=S.nsamp;
    vector<double> src = gen_source_signal(N, S.fs, rng, S.f0);
    // random azimuth
    double az = rng.uni()*2*PI - PI; // (-pi, pi]
    array<double,2> u = unit_from_angle(az);
    // far-field: delay at mic i: tau_i = - (ri · u)/c
    vector<double> s0(N,0), s1(N,0), s2(N,0);
    vector<vector<double>> sig = {s0,s1,s2};
    for(int i=0;i<3;i++){
        array<double,2> r = {geom.pos[i][0], geom.pos[i][1]};
        double tau = - (r[0]*u[0]+r[1]*u[1]) / S.c;
        double ds = tau * S.fs;
        apply_delay_add(sig[i], src, ds, 1.0);
        // Add noise to reach SNR
    }
    // Optional synthetic reverberation before sensor noise.
    apply_simple_reverb(sig, S, rng);

    // Normalize power & add noise
    // estimate power per channel
    for(int i=0;i<3;i++){
        double p=0; for(double v: sig[i]) p+=v*v; p/=max(1,N);
        double snr = pow(10.0, S.snr_db/10.0);
        double noise_var = (p>0? p/snr : 1.0/snr);
        for(int n=0;n<N;n++) sig[i][n] += sqrt(noise_var) * rng.norm();
    }
    // Features
    Features feat = crossspectra_features(sig, F);
    Sample sm; sm.u_gt.push_back({u[0],u[1]}); sm.sig=move(sig); sm.feat=move(feat);

    // 1. порахуємо істинні τ для пар, виходячи з відомого напряму u_gt[0]
    std::array<double,3> true_taus{0.0,0.0,0.0};
    if (!sm.u_gt.empty()) {
        // u_gt[0] = (ux,uy)
        double ux = sm.u_gt[0][0];
        double uy = sm.u_gt[0][1];
        // позиції мікрофонів
        const auto& p0 = geom.pos[0];
        const auto& p1 = geom.pos[1];
        const auto& p2 = geom.pos[2];
        // швидкість звуку
        double c = 343.0;
        // τ_01 = ( (p0 - p1) · u ) / c
        auto tau_pair = [&](const std::array<double,2>& a,
                            const std::array<double,2>& b){
            double dx = a[0] - b[0];
            double dy = a[1] - b[1];
            return (dx*ux + dy*uy) / c;
        };
        true_taus[0] = tau_pair(p0,p1);
        true_taus[1] = tau_pair(p0,p2);
        true_taus[2] = tau_pair(p1,p2);
    }

    // 2. порахуємо істинні ФАЗИ для кожної пари і кожного біну
    //    φ_{ij}(f) = - 2π f * τ_{ij}
    int Nfft = F.nfft;
    int maxBin = (int)std::floor(F.fmax * Nfft / F.fs);
    if (maxBin < 1) maxBin = std::min(N/2, 1);
    maxBin = std::min(maxBin, Nfft/2);
    std::vector<float> true_phases;
    true_phases.reserve(3 * maxBin);
    auto push_phases_for_tau = [&](double tau){
        for (int b = 1; b <= maxBin; ++b){
            double freq = (double)b * F.fs / (double)N; // Гц
            double phi  = -2.0 * PI * freq * tau;     // рад
            // нормалізуємо у [-pi, pi] щоб уникнути розмотування
            while (phi >  PI) phi -= 2.0*PI;
            while (phi < -PI) phi += 2.0*PI;
            true_phases.push_back((float)phi);
        }
    };
    push_phases_for_tau(true_taus[0]);
    push_phases_for_tau(true_taus[1]);
    push_phases_for_tau(true_taus[2]);

    sm.true_taus.clear();
    sm.true_taus.push_back(true_taus);
    sm.true_phases = std::move(true_phases);

    return sm;
}

// Мульти-джерельний синтез: N ∈ [1, nsrc_max]
// sm.a_gt зберігає метрику гучності (RMS) кожного джерела на мікрофонах.
// ============================================================================
// Realistic room reverberation via the image-source method (Allen & Berkley).
// The array sits at height array_z near the room centre in the horizontal
// plane; a source at azimuth `az` and distance `src_dist` is placed in the
// same horizontal plane. We enumerate image sources up to rir_order per axis,
// each contributing a delayed, attenuated copy (spherical spreading 1/r and
// wall reflection coefficient beta from the target RT60 via Eyring/Sabine).
// This is a finite shoebox image-source RIR, not a hand-placed echo list.
// ============================================================================
static double rir_beta_from_rt60(double rt60, double Lx, double Ly, double Lz){
    // Sabine: RT60 = 0.161 * V / (A), A = absorption area = alpha * S_total.
    double V = Lx*Ly*Lz;
    double Stot = 2.0*(Lx*Ly + Ly*Lz + Lx*Lz);
    if(rt60 < 1e-3 || Stot < 1e-9) return 0.0;
    double alpha = 0.161 * V / (rt60 * Stot);
    if(alpha > 1.0) alpha = 1.0;          // fully absorbing cap
    double beta = std::sqrt(std::max(0.0, 1.0 - alpha)); // pressure reflection coeff
    return beta;
}

// Build the impulse response (in samples) from a source point to one mic point.
// The reflection count follows the image-lattice identity |2n-s| on each axis.
// This corrects the former |n|+s approximation, which attenuated some image
// families by the wrong number of wall reflections.
static std::vector<double> image_source_rir(const std::array<double,3>& src,
                                            const std::array<double,3>& mic,
                                            const SynthConf& S){
    const double Lx=S.room_lx, Ly=S.room_ly, Lz=S.room_lz;
    const double beta = rir_beta_from_rt60(S.rir_rt60, Lx, Ly, Lz);
    const int P = std::max(1,S.rir_order);
    const double c = S.c, fs = S.fs;
    // Keep a little margin beyond the nominal decay time. The diagnostic below
    // reports the actually realised T30; the requested RT60 is not assumed.
    int Lh = std::max(64, (int)std::llround((S.rir_rt60*1.25 + 0.03) * fs));
    std::vector<double> h(Lh, 0.0);
    for(int nx=-P; nx<=P; ++nx)
    for(int ny=-P; ny<=P; ++ny)
    for(int nz=-P; nz<=P; ++nz){
        for(int sx=0; sx<2; ++sx)
        for(int sy=0; sy<2; ++sy)
        for(int sz=0; sz<2; ++sz){
            double ix = (sx? -src[0] : src[0]) + 2.0*nx*Lx;
            double iy = (sy? -src[1] : src[1]) + 2.0*ny*Ly;
            double iz = (sz? -src[2] : src[2]) + 2.0*nz*Lz;
            double dx=ix-mic[0], dy=iy-mic[1], dz=iz-mic[2];
            double dist = std::sqrt(dx*dx+dy*dy+dz*dz);
            if(dist < 1e-6) dist = 1e-6;
            const int rx=std::abs(2*nx-sx);
            const int ry=std::abs(2*ny-sy);
            const int rz=std::abs(2*nz-sz);
            const int refl=rx+ry+rz;
            double amp = std::pow(beta, refl) / dist;
            double td = dist / c * fs;
            int idx = (int)std::floor(td);
            double frac = td - idx;
            if(idx>=0 && idx+1 < Lh){
                h[idx]   += amp*(1.0-frac);
                h[idx+1] += amp*frac;
            }
        }
    }
    return h;
}

// Legacy onset-frame convolution. This intentionally truncates everything
// outside the first output frame and is retained only to reproduce the old
// preliminary CSVs (--rir_onset_frame). It must not be used for RT60 claims.
static void convolve_add(std::vector<double>& out, const std::vector<double>& x,
                         const std::vector<double>& h, double gain){
    const int N=(int)out.size(), M=(int)h.size();
    for(int m=0;m<M;++m){
        double hm=h[m]*gain; if(hm==0.0) continue;
        for(int n=0;n+m<N;++n) out[n+m] += hm*x[n];
    }
}

static std::vector<double> fold_rir_periodic(const std::vector<double>& h, int N){
    std::vector<double> f(std::max(1,N),0.0);
    for(size_t i=0;i<h.size();++i) f[i%(size_t)f.size()] += h[i];
    return f;
}

static void circular_convolve_add_fft(std::vector<double>& out,
                                      const std::vector<double>& x,
                                      const std::vector<double>& hfold,
                                      double gain){
    const int N=(int)out.size();
    if(N<=0 || (int)x.size()!=N || (int)hfold.size()!=N) return;
    if((N&(N-1))!=0) throw std::runtime_error("RIR steady-state mode requires a power-of-two frame length");
    std::vector<cd> X(N),H(N);
    for(int i=0;i<N;++i){ X[i]=cd(x[i],0.0); H[i]=cd(hfold[i],0.0); }
    fft(X,false); fft(H,false);
    for(int i=0;i<N;++i) X[i]*=H[i];
    fft(X,true);
    for(int i=0;i<N;++i) out[i]+=gain*X[i].real();
}

static std::string rir_cache_signature(const MicGeom& geom,const SynthConf& S){
    std::ostringstream os; os<<std::setprecision(17)
      <<S.fs<<'|'<<S.nsamp<<'|'<<S.c<<'|'<<S.room_lx<<'|'<<S.room_ly<<'|'<<S.room_lz
      <<'|'<<S.rir_rt60<<'|'<<S.rir_order<<'|'<<S.src_dist<<'|'<<S.array_z<<'|'<<S.rir_az_bins;
    for(const auto&p:geom.pos) os<<'|'<<p[0]<<'|'<<p[1];
    return os.str();
}

// Full-tail stationary block filtering. The complete linear RIR is folded onto
// the DFT frame and applied as H[k]X[k]. This is the standard steady-state
// frequency-domain interpretation of a finite analysis block and, unlike the
// legacy onset frame, includes the entire simulated decay. RIRs are cached on
// a fine azimuth lattice to make the full experiment tractable; 720 bins imply
// at most 0.25 degrees of source-position quantisation.
static const std::array<std::vector<double>,3>& cached_folded_rirs(
        double az,const MicGeom& geom,const SynthConf& S){
    static std::string active_sig;
    static std::unordered_map<int,std::array<std::vector<double>,3>> cache;
    const std::string sig=rir_cache_signature(geom,S);
    if(sig!=active_sig){ cache.clear(); active_sig=sig; }
    const int B=std::max(90,S.rir_az_bins);
    double w=std::fmod(az+2.0*PI,2.0*PI); if(w<0) w+=2.0*PI;
    int bin=(int)std::llround(w/(2.0*PI)*(double)B)%B;
    auto it=cache.find(bin); if(it!=cache.end()) return it->second;
    const double aq=2.0*PI*(double)bin/(double)B;
    const auto u=unit_from_angle(aq);
    const std::array<double,3> ctr={S.room_lx*0.5,S.room_ly*0.5,S.array_z};
    const std::array<double,3> src={ctr[0]+S.src_dist*u[0],ctr[1]+S.src_dist*u[1],ctr[2]};
    std::array<std::vector<double>,3> folded;
    for(int i=0;i<3;++i){
        const std::array<double,3> mic={ctr[0]+geom.pos[i][0],ctr[1]+geom.pos[i][1],ctr[2]};
        folded[i]=fold_rir_periodic(image_source_rir(src,mic,S),S.nsamp);
    }
    return cache.emplace(bin,std::move(folded)).first->second;
}

static double estimate_rir_t30(const std::vector<double>& h,double fs){
    if(h.empty()||fs<=0) return std::numeric_limits<double>::quiet_NaN();
    std::vector<double> e(h.size()+1,0.0);
    for(int i=(int)h.size()-1;i>=0;--i) e[i]=e[i+1]+h[i]*h[i];
    if(e[0]<=1e-30) return std::numeric_limits<double>::quiet_NaN();
    double sx=0,sy=0,sxx=0,sxy=0; int n=0;
    for(size_t i=0;i<h.size();++i){
        double db=10.0*std::log10(std::max(1e-30,e[i]/e[0]));
        if(db<=-5.0 && db>=-35.0){
            double t=(double)i/fs; sx+=t; sy+=db; sxx+=t*t; sxy+=t*db; ++n;
        }
    }
    double den=n*sxx-sx*sx;
    if(n<8||std::fabs(den)<1e-20) return std::numeric_limits<double>::quiet_NaN();
    double slope=(n*sxy-sx*sy)/den;
    return slope<0 ? -60.0/slope : std::numeric_limits<double>::quiet_NaN();
}

static void write_rir_diagnostic_csv(const std::string& path,const MicGeom& geom,const SynthConf& S){
    std::ofstream f(path); if(!f) throw std::runtime_error("cannot write RIR diagnostic: "+path);
    f<<std::setprecision(12)
     <<"azimuth_deg,mic,target_rt60_s,estimated_t30_s,first_frame_energy_fraction,last_nonzero_s,beta,rir_order,rir_length_samples,frame_length_samples\n";
    const std::array<double,3> ctr={S.room_lx*0.5,S.room_ly*0.5,S.array_z};
    for(int adeg=0;adeg<360;adeg+=45){
        double az=adeg*PI/180.0; auto u=unit_from_angle(az);
        std::array<double,3> src={ctr[0]+S.src_dist*u[0],ctr[1]+S.src_dist*u[1],ctr[2]};
        for(int mi=0;mi<3;++mi){
            std::array<double,3> mic={ctr[0]+geom.pos[mi][0],ctr[1]+geom.pos[mi][1],ctr[2]};
            auto h=image_source_rir(src,mic,S);
            double et=0,ef=0; size_t last=0;
            for(size_t i=0;i<h.size();++i){ double q=h[i]*h[i]; et+=q; if(i<(size_t)S.nsamp) ef+=q; if(std::fabs(h[i])>1e-15) last=i; }
            f<<adeg<<','<<mi<<','<<S.rir_rt60<<','<<estimate_rir_t30(h,S.fs)<<','
             <<(et>0?ef/et:0.0)<<','<<(double)last/S.fs<<','
             <<rir_beta_from_rt60(S.rir_rt60,S.room_lx,S.room_ly,S.room_lz)<<','
             <<S.rir_order<<','<<h.size()<<','<<S.nsamp<<"\n";
        }
    }
    std::cerr<<"[RIR] diagnostic written to "<<path<<"\n";
}

// Multi-source synthesis with a genuine room RIR. Exactly Nsrc sources.
static Sample synth_multi_rir(const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                              RNG& rng, const std::vector<double>& az_fixed){
    const int Nsam = S.nsamp;
    const int Nsrc = std::max(1, (int)az_fixed.size());
    std::vector<std::vector<double>> sig(3, std::vector<double>(Nsam, 0.0));
    Sample sm; sm.u_gt.reserve(Nsrc); sm.a_gt.reserve(Nsrc);
    // room centre; array in horizontal plane at array_z
    std::array<double,3> ctr = {S.room_lx*0.5, S.room_ly*0.5, S.array_z};
    std::array<std::array<double,3>,3> mic3;
    for(int i=0;i<3;i++) mic3[i] = { ctr[0]+geom.pos[i][0], ctr[1]+geom.pos[i][1], ctr[2] };

    auto far_enough=[&](double a, const std::vector<double>& A){
        for(double b:A){ if(std::fabs(ang_diff_rad(a,b)) < g_min_sep_deg*PI/180.0) return false; }
        return true;
    };
    (void)far_enough;
    for(int si=0; si<Nsrc; ++si){
        double az = az_fixed[si];
        std::array<double,2> u = unit_from_angle(az);
        sm.u_gt.push_back({u[0],u[1]});
        // source point in room (same horizontal plane as array)
        std::array<double,3> src = { ctr[0]+S.src_dist*u[0], ctr[1]+S.src_dist*u[1], ctr[2] };

        double a_lin = 0.7 + 0.6*rng.uni();
        std::vector<double> s0 = gen_source_signal(Nsam, S.fs, rng, S.f0*(0.9+0.2*rng.uni()));
        double rms=0; for(double v:s0) rms+=v*v; rms = Nsam>0? std::sqrt(rms/Nsam):0.0;
        sm.a_gt.push_back(a_lin*rms);

        if(S.rir_steady_state){
            const auto& hf=cached_folded_rirs(az,geom,S);
            for(int i=0;i<3;i++) circular_convolve_add_fft(sig[i],s0,hf[i],a_lin);
        }else{
            for(int i=0;i<3;i++){
                auto h=image_source_rir(src,mic3[i],S);
                convolve_add(sig[i],s0,h,a_lin);
            }
        }
    }
    // sensor noise to hit target SNR per channel
    for(int i=0;i<3;i++){
        double p=0; for(double v: sig[i]) p+=v*v; p/=std::max(1,Nsam);
        double snr = std::pow(10.0, S.snr_db/10.0);
        double noise_var = (p>0? p/snr : 1.0/snr);
        for(int n=0;n<Nsam;n++) sig[i][n] += std::sqrt(noise_var) * rng.norm();
    }
    sm.sig = std::move(sig);
    sm.feat = crossspectra_features(sm.sig, F);
    return sm;
}


Sample synth_multi(const MicGeom& geom, const SynthConf& S, const FeatConf& F, RNG& rng, int nsrc_max){
    const int Nsam = S.nsamp;
    const int Nsrc = max(1, (int)(1 + (rng.uni() * nsrc_max))) ; // рівноймовірно 1..nsrc_max
    vector<vector<double>> sig(3, vector<double>(Nsam, 0.0));
    Sample sm; sm.u_gt.reserve(Nsrc); sm.a_gt.reserve(Nsrc);

    // обмежимо мін. кутову відстань між джерелами (щоб не злипалися занадто часто)
    auto far_enough = [](double a, const vector<double>& A){
        for(double b: A){
            double d = fabs( ang_diff_rad(a, b) );
            if(d < g_min_sep_deg * PI/180.0) return false; // >= g_min_sep_deg
        }
        return true;
    };
    vector<double> az_list; az_list.reserve(Nsrc);
    for(int s=0;s<Nsrc;s++){
        // підбираємо азимут із відштовхуванням від вже обраних
        double az;
        int it=0;
        do{ az = rng.uni()*2*PI - PI; } while(!far_enough(az, az_list) && ++it<32);
        az_list.push_back(az);
        array<double,2> u = unit_from_angle(az);
        sm.u_gt.push_back({u[0], u[1]});

        // істинні τ для цього джерела в геометрії мікрофонів (пари 0-1, 0-2, 1-2)
        std::array<double,3> taus_src{0.0, 0.0, 0.0};
        {
            const auto& p0 = geom.pos[0];
            const auto& p1 = geom.pos[1];
            const auto& p2 = geom.pos[2];
            auto tau_pair = [&](const std::array<double,2>& a,
                                const std::array<double,2>& b){
                double dx = a[0] - b[0];
                double dy = a[1] - b[1];
                return (dx*u[0] + dy*u[1]) / S.c;
            };
            taus_src[0] = tau_pair(p0, p1);
            taus_src[1] = tau_pair(p0, p2);
            taus_src[2] = tau_pair(p1, p2);
        }
        sm.true_taus.push_back(taus_src);

        // базовий лінійний масштаб "силу" джерела
        double a_lin = 0.7 + 0.6*rng.uni(); // ~[0.7..1.3]

        // згенеруємо власний сигнал джерела
        vector<double> src = gen_source_signal(Nsam, S.fs, rng, S.f0*(0.9+0.2*rng.uni()));

        // порахуємо RMS цього джерела
        double rms_src = 0.0;
        for(double v : src) rms_src += v*v;
        rms_src = (Nsam > 0) ? std::sqrt(rms_src / Nsam) : 0.0;

        // метрика гучності: RMS сигналу джерела, помножений на його масштаб a_lin
        double loudness = a_lin * rms_src;
        sm.a_gt.push_back(loudness);

        // додамо на кожен мікрофон із відповідною затримкою
        for(int i=0;i<3;i++){
            array<double,2> r = {geom.pos[i][0], geom.pos[i][1]};
            double tau = - (r[0]*u[0]+r[1]*u[1]) / S.c;
            double ds = tau * S.fs;
            apply_delay_add(sig[i], src, ds, a_lin);
        }
    }
    // Optional synthetic reverberation before sensor noise.
    apply_simple_reverb(sig, S, rng);

    // додамо шум під заданий SNR (по кожному каналу)
    for(int i=0;i<3;i++){
        double p=0; for(double v: sig[i]) p+=v*v; p/=max(1,Nsam);
        double snr = pow(10.0, S.snr_db/10.0);
        double noise_var = (p>0? p/snr : 1.0/snr);
        for(int n=0;n<Nsam;n++) sig[i][n] += sqrt(noise_var) * rng.norm();
    }
    // Фічі
    sm.sig = move(sig);
    sm.feat = crossspectra_features(sm.sig, F);
    return sm;
}

// Фіксований мульти-джерельний синтез: Nsrc = az_list.size(), азимути задані.
// Корисно для тесту стабільності слотів у часі (одні й ті самі джерела протягом послідовності кадрів).
Sample synth_multi_fixed(const MicGeom& geom, const SynthConf& S, const FeatConf& F, RNG& rng,
                         const std::vector<double>& az_list){
    const int Nsam = S.nsamp;
    const int Nsrc = (int)az_list.size();
    if(Nsrc<=0) throw std::runtime_error("synth_multi_fixed: empty az_list");
    vector<vector<double>> sig(3, vector<double>(Nsam, 0.0));
    Sample sm; sm.u_gt.reserve(Nsrc); sm.a_gt.reserve(Nsrc);

    for(int s=0;s<Nsrc;s++){
        const double az = az_list[s];
        array<double,2> u = unit_from_angle(az);
        sm.u_gt.push_back({u[0], u[1]});

        // істинні τ для цього джерела в геометрії мікрофонів (пари 0-1, 0-2, 1-2)
        std::array<double,3> taus_src{0.0, 0.0, 0.0};
        {
            const auto& p0 = geom.pos[0];
            const auto& p1 = geom.pos[1];
            const auto& p2 = geom.pos[2];
            auto tau_pair = [&](const std::array<double,2>& a,
                                const std::array<double,2>& b){
                double dx = a[0] - b[0];
                double dy = a[1] - b[1];
                return (dx*u[0] + dy*u[1]) / S.c;
            };
            taus_src[0] = tau_pair(p0, p1);
            taus_src[1] = tau_pair(p0, p2);
            taus_src[2] = tau_pair(p1, p2);
        }
        sm.true_taus.push_back(taus_src);

        // базовий лінійний масштаб "силу" джерела
        double a_lin = 0.7 + 0.6*rng.uni(); // ~[0.7..1.3]

        // згенеруємо власний сигнал джерела
        vector<double> src = gen_source_signal(Nsam, S.fs, rng, S.f0*(0.9+0.2*rng.uni()));

        // порахуємо RMS цього джерела
        double rms_src = 0.0;
        for(double v : src) rms_src += v*v;
        rms_src = (Nsam > 0) ? std::sqrt(rms_src / Nsam) : 0.0;

        // метрика гучності: RMS сигналу джерела, помножений на його масштаб a_lin
        double loudness = a_lin * rms_src;
        sm.a_gt.push_back(loudness);

        // додамо на кожен мікрофон із відповідною затримкою
        for(int i=0;i<3;i++){
            array<double,2> r = {geom.pos[i][0], geom.pos[i][1]};
            double tau = - (r[0]*u[0]+r[1]*u[1]) / S.c;
            double ds = tau * S.fs;
            apply_delay_add(sig[i], src, ds, a_lin);
        }
    }
    // Optional synthetic reverberation before sensor noise.
    apply_simple_reverb(sig, S, rng);

    // додамо шум під заданий SNR (по кожному каналу)
    for(int i=0;i<3;i++){
        double p=0; for(double v: sig[i]) p+=v*v; p/=max(1,Nsam);
        double snr = pow(10.0, S.snr_db/10.0);
        double noise_var = (p>0? p/snr : 1.0/snr);
        for(int n=0;n<Nsam;n++) sig[i][n] += sqrt(noise_var) * rng.norm();
    }
    // Фічі
    sm.sig = move(sig);
    sm.feat = crossspectra_features(sm.sig, F);
    return sm;
}

// Побудувати послідовність (T кадрів) з фіксованими джерелами (для оцінки "стрибають/не стрибають" між слотами).
static std::vector<Sample> make_sequence_samples(int seq_count, int T, const MicGeom& geom, const SynthConf& S,
                                                 const FeatConf& F, RNG& rng, int nsrc){
    std::vector<Sample> out;
    if(seq_count<=0 || T<=0) return out;
    out.reserve((size_t)seq_count * (size_t)T);

    // мін. кутова відстань між джерелами (щоб не злипалися занадто часто)
    auto far_enough = [](double a, const vector<double>& A){
        for(double b: A){
            double d = fabs( ang_diff_rad(a, b) );
            if(d < g_min_sep_deg * PI/180.0) return false; // >= g_min_sep_deg
        }
        return true;
    };

    for(int q=0;q<seq_count;q++){
        vector<double> az_list; az_list.reserve(nsrc);
        for(int s=0;s<nsrc;s++){
            double az; int it=0;
            do{ az = rng.uni()*2*PI - PI; } while(!far_enough(az, az_list) && ++it<32);
            az_list.push_back(az);
        }
        for(int t=0;t<T;t++){
            out.push_back( synth_multi_fixed(geom, S, F, rng, az_list) );
        }
    }
    return out;
}


// ---------- Dataset ----------
struct Dataset {
    vector<Sample> items;
};

Dataset make_dataset(size_t count, const MicGeom& geom, const SynthConf& S, const FeatConf& F, RNG& rng, int nsrc_max){
    Dataset D; D.items.reserve(count);
    Timer tt;
    //for(size_t i=0;i<count;i++){
    //    D.items.push_back( synth_multi(geom,S,F,rng, nsrc_max) );
    //    if((i+1)%max<size_t>(1,count/50)==0) progress_bar(i, count, tt.sec(), "[synth]");
    //}
    for(size_t i=0;i<count;i++){
        D.items.push_back( synth_multi(geom, S, F, rng, nsrc_max) );

        if((i+1)%max<size_t>(1,count/50)==0)
            progress_bar(i, count, tt.sec(), "[synth]");
    }
    progress_done(tt.sec(), "[synth]");
    return D;
}


static vector<double> make_random_separated_azimuths(RNG& rng, int nsrc, double min_sep_deg=-1.0){
    if(min_sep_deg < 0.0) min_sep_deg = g_min_sep_deg;
    vector<double> az_list; az_list.reserve(max(0, nsrc));
    const double min_sep = min_sep_deg * PI / 180.0;
    for(int s=0; s<nsrc; ++s){
        double az=0.0; int it=0;
        auto ok = [&](double a){
            for(double b: az_list){
                if(fabs(ang_diff_rad((float)a, (float)b)) < min_sep) return false;
            }
            return true;
        };
        do { az = rng.uni()*2.0*PI - PI; } while(!ok(az) && ++it < 128);
        az_list.push_back(az);
    }
    return az_list;
}

Dataset make_dataset_exact_sources(size_t count, const MicGeom& geom, const SynthConf& S,
                                   const FeatConf& F, RNG& rng, int nsrc_exact){
    Dataset D; D.items.reserve(count);
    nsrc_exact = max(1, nsrc_exact);
    Timer tt;
    for(size_t i=0;i<count;i++){
        auto az_list = make_random_separated_azimuths(rng, nsrc_exact);
        D.items.push_back( S.use_rir ? synth_multi_rir(geom, S, F, rng, az_list)
                                     : synth_multi_fixed(geom, S, F, rng, az_list) );
        if((i+1)%max<size_t>(1,count/50)==0)
            progress_bar(i, count, tt.sec(), "[synth/exact]");
    }
    progress_done(tt.sec(), "[synth/exact]");
    return D;
}

// ---------- Training / Validation ----------
struct Args {
    int train=20000, val=4000, epochs=15, batch=1; // sample-wise Adam: optimizer batch is always 1 (see review)
    int nfft=1024; double fs=48000.0; double fmax=6000.0;
    double d=0.2; double snr=10.0; int h1=256, h2=128; double lr=5e-4;
    double feat_scale=1e-3;
    int feat_phat=0;
    int nsamp=1024;
    unsigned seed=12345;
    int repeats=1; // repeats for quick_auto (mean±std)
    string weights_out="weights.txt";
    string svg_out="azimuth_linear.svg";
    // CTM options + comparison mode
    int ctm_h=192, ctm_T=6;
    bool compare=false; // train & validate MLP and CTM side-by-side
    // --- Multi-head ---
    int multihead=1;  // 0=звичайний режим, 1=slot-based
    int slots=3;      // K
    int nsrc_max=3;  // максимум GT-джерел у семплі; за замовч. = slots
    // поріг впевненості для фільтрації слотів у валідації
    double th_s=0.35;
    // Optional inference-time post-refinement: GCC-PHAT peak search constrained by predicted direction
    bool   refine_gcc    = false;
    double refine_th_s   = -1.0;   // <0 => use th_s
    double refine_win_ms = 1.5;    // half-window (ms) around expected tau
    // ваги лоссів та калібрування s
    double w_s=2.0;      // вага BCE для s (було 1.0 → підняли за замовч.)
    double pos_w=1.0;    // pos_weight для BCE(s)
    double w_cov=0.20;   // вага coverage терма (sum s ≈ min(N,K))
    // ранжування впевненостей matched vs інші
    double w_rank=0.5;   // вага rank-hinge
    double m_rank=0.10;  // margin для rank-hinge
    int feat_norm = 1; // 0=none,1=tanh,2=zscore
    int feat_zscore_online=1;
    double w_phys=0.0;   // вага «фізичного» (PINN-like) терма на TDOA
    PhysMode phys_mode = PhysMode::Geom;  // режим PINN: geom/phase/both/off
    // --- Phase / attenuation / identity extensions ---
    double w_phase=0.0;  // вага фазового фіз. терму (по крос-спектрам), 0=off
    double w_att=0.0;    // вага енергетичного/амплітудного фіз. терму, 0=off
    int    emb_dim=0;    // розмір head-embedding (0=off)
    double w_contrast=0.0; // вага контрастивного терму для embedding

    // --- Object-physics in time (identity/inertia) during tracking & training ---
    double w_track_emb=0.0; // вага embedding-складової в Hungarian (0=off); працює якщо emb_dim>0
    double track_emb_scale_deg=30.0; // скільки «градусів» коштує повна несхожість embedding (1-dot)
    int    train_seq_T=6;        // довжина міні-послідовності для temporal-тренування (>=2)

    // --- Temporal assignment / tracking ---
    bool   temporal_assign=false; // якщо 1 — під час валідації робимо Hungarian з інерцією (для трекінгу)
    double inertia=0.7;           // [0..1], вага інерції (чим більше — тим стабільніший слот)
    int    auto_exp = 0;       // запустити серію автоекспериментів
    int    quick_auto = 0;    // швидкий автотест (MLP vs geom-PINN, MAE + slot stability)

    // Article-strength experiment blocks. These keep only the concepts present in the papers:
    // GCC/cross-spectra, MLP multi-head, geometric PINN, phase-consistent PINN,
    // robustness, generalization, and computational cost.
    int article_ablation = 0;
    int article_generalization = 0;
    int article_reverb = 0;
    int article_complexity = 0;
    int article_full = 0;
    int article_plots_only = 0;
    int article_epochs_sweep = 0;
    int article_wphys_sweep = 0;
    string wphys_list = "0,0.001,0.01,0.1,1.0";
    int article_wphase_sweep = 0;
    string wphase_list = "0,0.001,0.01,0.1,1.0";
    bool phase_phat = false; // PHAT-whitened (phase-only) phase loss
    bool dump_errors = false; // dump per-sample error distributions
    double min_sep_deg = 10.0; // min angular separation between sources
    bool calib_conf = false; double calib_sigma = 15.0; // calibrated reliability
    string signal_mode = "tone"; // tone|broadband|harmonic|noisy
    bool optimal_match = false; // Hungarian training assignment
    bool article_cnn = false;   // legacy CNN experiment (kept for compatibility)
    bool article_cnn_fair = false; // exact-N train/validation/test protocol with tuned fair SRP baseline
    bool cnn_phys = false;      // legacy PHAT-derived geometry-map regularizer
    bool cnn_cross_spectral = false; // full complex cross-spectral operator residual
    double w_cs = 0.0;          // weight of the operator residual
    int cs_bins = 24;           // strongest frequency bins used by the residual
    int cs_peak_window = 4;     // local soft-argmax radius around each predicted peak
    double cs_temperature = 0.35; // local softmax temperature
    double cs_ridge = 1e-5;     // ridge term in per-frequency non-negative LS
    int cs_warmup_epochs = 2;   // data-only warm-up before enabling operator loss
    int cs_candidates = 8;      // candidate peaks for operator-residual reranking
    bool cs_rerank = false;     // evaluate residual-based candidate reranking
    bool cs_diffuse = false;    // add isotropic diffuse-field nuisance atom
    double cs_huber_delta = 0.0; // pseudo-Huber scale; 0 keeps squared residual
    int cs_welch_nfft = 0;      // 0=single full-frame periodogram, else Welch segment FFT
    bool cs_hybrid_rerank = false; // validation-gated operator reranking with SRP/CNN fallback
    // --- Four reverberation-robustness methods (each independently switchable) ---
    bool cs_subband_gate = false;    // (1) per-bin soft weighting by each bin's own fit
    int  cs_early_refl = 0;          // (2) add this many free directional reflection atoms
    double cs_precedence_ms = 0.0;   // (3) time-window emphasizing the first X ms (direct path)
    bool cs_coherence_weight = false;// (4) weight bins by inter-pair magnitude-squared coherence
    string cs_gate_list = "0.06,0.08,0.10,0.12,0.15,0.20,0.30";
    int  test = 2000;           // held-out test examples for the fair protocol
    int  nsrc_exact = 3;        // exact number of simultaneous sources in every fair-protocol example
    string fair_thresholds = "0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70";
    string fair_prefix = "fair_cnn";
    int  cnn_grid = 180;        // SRP map azimuth bins
    int  cnn_channels = 16;
    int  cnn_ksize = 9;
    double cnn_sigma = 3.0;     // target bump width (bins)
    double cnn_rel_thr = 0.30;  // peak rel threshold at eval
    double f0 = 1000.0;
    int resume = 0;
    string epochs_list = "5,10,15,25,40,60";

    // Synthetic reverberation parameters used by article_reverb/generalization.
    int    reverb_echoes = 0;
    double reverb_decay = 0.35;
    double reverb_delay_min_ms = 1.0;
    double reverb_delay_max_ms = 8.0;
    // Image-source room reverberation (realistic RIR).
    bool   use_rir = false;      // enable image-source room model
    double room_lx = 6.0, room_ly = 5.0, room_lz = 3.0; // room dimensions (m)
    double rir_rt60 = 0.3;       // nominal target RT60 (s); verified by diagnostic
    int    rir_order = 6;        // image-lattice extent per axis
    double src_dist = 2.0;       // source distance from array center (m)
    double array_z = 1.5;        // array height (m)
    bool   rir_steady_state = true;
    int    rir_az_bins = 720;
    string rir_diagnostic_csv;

    // Додаткові стрес-тести для однієї вже натренованої моделі:
    // 1) шумовий sweep по SNR (20, 10, 0, -5 dB),
    // 2) domain shift (clean→clean, clean→noisy, clean→geo+10%).
    // Запускається окремо від auto_exp.
    bool  stress_tests = false;
    bool additionalInputs = false;

    // Режим навчання / порівняння:
    // fixed   – рівно epochs епох;
    // early   – early stopping за валідаційною помилкою;
    // budget  – обмеження за часом тренування (budget_sec).
    TrainMode train_mode = TrainMode::EarlyStop;
    int       es_patience = 10;
    double    budget_sec  = 0.0;   // 0 = без обмеження

    bool   no_amp       = true;    // disable amplitude output (article standard: w_k=s_k)
};

// ---- Inference-time refinement (GCC window around predicted tau) ----
// (kept as globals so we don't have to thread new params through every helper)
static bool   g_refine_gcc    = false;
static double g_refine_th_s   = -1.0;   // <0 => use th_s
static double g_refine_win_ms = 1.5;    // half-window around expected tau

Args parse_args(int argc, char** argv){
    Args A;
    for(int i=1;i<argc;i++){
        string s=argv[i];
        auto getd=[&](double& v){ if(i+1<argc) v=stod(argv[++i]); };
        auto geti=[&](int& v){ if(i+1<argc) v=stoi(argv[++i]); };
        if(s=="--train") geti(A.train);
        else if(s=="--val") geti(A.val);
        else if(s=="--epochs") geti(A.epochs);
        else if(s=="--batch") geti(A.batch);
        else if(s=="--fs") { double tmp; getd(tmp); A.fs=tmp; }
        else if(s=="--nfft") geti(A.nfft);
        else if(s=="--fmax") { double tmp; getd(tmp); A.fmax=tmp; }
        else if(s=="--feat_scale") { double tmp; getd(tmp); A.feat_scale=tmp; }
        else if(s=="--feat_phat") { int v; geti(v); A.feat_phat = v; }
        else if(s=="--d") { double tmp; getd(tmp); A.d=tmp; }
        else if(s=="--snr") { double tmp; getd(tmp); A.snr=tmp; }
        else if(s=="--h1") geti(A.h1);
        else if(s=="--h2") geti(A.h2);
        else if(s=="--lr") { double tmp; getd(tmp); A.lr=tmp; }
        else if(s=="--seed"){ unsigned x; if(i+1<argc){ x=(unsigned)stoul(argv[++i]); A.seed=x; } }
        else if(s=="--weights") { if(i+1<argc) A.weights_out=argv[++i]; }
        else if(s=="--svg") { if(i+1<argc) A.svg_out=argv[++i]; }
        else if(s=="--ctm_h") geti(A.ctm_h);
        else if(s=="--ctm_T") geti(A.ctm_T);
        else if(s=="--compare"){ int v; geti(v); A.compare = (v!=0); }
        else if(s=="--multihead"){ int v; geti(v); A.multihead = v; }
        else if(s=="--slots") geti(A.slots);
        else if(s=="--nsrc_max") geti(A.nsrc_max);
        else if(s=="--th_s"){ double v; getd(v); A.th_s=v; }
        else if(s=="--refine_gcc"){ int v; geti(v); A.refine_gcc = (v!=0); }
        else if(s=="--phase_phat"){ A.phase_phat = true; }
        else if(s=="--dump_errors"){ A.dump_errors = true; }
        else if(s=="--min_sep_deg"){ double v; getd(v); if(v>0) A.min_sep_deg=v; }
        else if(s=="--calib_conf"){ A.calib_conf = true; }
        else if(s=="--calib_sigma"){ double v; getd(v); if(v>0) A.calib_sigma=v; }
        else if(s=="--signal_mode" && i+1<argc){ A.signal_mode = argv[++i]; }
        else if(s=="--optimal_match"){ A.optimal_match = true; }
        else if(s=="--article_cnn"){ A.article_cnn = true; }
        else if(s=="--article_cnn_fair"){ A.article_cnn_fair = true; }
        else if(s=="--cnn_phys"){ A.cnn_phys = true; }
        else if(s=="--cnn_cross_spectral"){ A.cnn_cross_spectral = true; }
        else if(s=="--w_cs"){ double v; getd(v); if(v>=0) A.w_cs=v; }
        else if(s=="--cs_bins"){ int v; geti(v); if(v>0) A.cs_bins=v; }
        else if(s=="--cs_peak_window"){ int v; geti(v); if(v>=1) A.cs_peak_window=v; }
        else if(s=="--cs_temperature"){ double v; getd(v); if(v>0) A.cs_temperature=v; }
        else if(s=="--cs_ridge"){ double v; getd(v); if(v>=0) A.cs_ridge=v; }
        else if(s=="--cs_warmup_epochs"){ int v; geti(v); if(v>=0) A.cs_warmup_epochs=v; }
        else if(s=="--cs_candidates"){ int v; geti(v); if(v>=3) A.cs_candidates=v; }
        else if(s=="--cs_rerank"){ A.cs_rerank = true; }
        else if(s=="--cs_diffuse"){ A.cs_diffuse = true; }
        else if(s=="--cs_huber_delta"){ double v; getd(v); if(v>=0) A.cs_huber_delta=v; }
        else if(s=="--cs_welch_nfft"){ int v; geti(v); if(v>=0) A.cs_welch_nfft=v; }
        else if(s=="--cs_hybrid_rerank"){ A.cs_hybrid_rerank = true; }
        else if(s=="--cs_subband_gate"){ A.cs_subband_gate = true; }
        else if(s=="--cs_early_reflections"){ int v; geti(v); if(v>=0) A.cs_early_refl=v; }
        else if(s=="--cs_precedence_ms"){ double v; getd(v); if(v>=0) A.cs_precedence_ms=v; }
        else if(s=="--cs_coherence_weight"){ A.cs_coherence_weight = true; }
        else if(s=="--cs_gate_list" && i+1<argc){ A.cs_gate_list=argv[++i]; }
        else if(s=="--test"){ int v; geti(v); if(v>0) A.test=v; }
        else if(s=="--nsrc_exact"){ int v; geti(v); if(v>0) A.nsrc_exact=v; }
        else if(s=="--use_rir"){ A.use_rir = true; }
        else if(s=="--rir_rt60"){ double v; getd(v); if(v>=0) A.rir_rt60=v; }
        else if(s=="--rir_order"){ int v; geti(v); if(v>0) A.rir_order=v; }
        else if(s=="--src_dist"){ double v; getd(v); if(v>0) A.src_dist=v; }
        else if(s=="--room_lx"){ double v; getd(v); if(v>0) A.room_lx=v; }
        else if(s=="--room_ly"){ double v; getd(v); if(v>0) A.room_ly=v; }
        else if(s=="--room_lz"){ double v; getd(v); if(v>0) A.room_lz=v; }
        else if(s=="--array_z"){ double v; getd(v); if(v>0) A.array_z=v; }
        else if(s=="--rir_az_bins"){ int v; geti(v); if(v>=90) A.rir_az_bins=v; }
        else if(s=="--rir_onset_frame"){ A.rir_steady_state=false; }
        else if(s=="--rir_steady_state"){ A.rir_steady_state=true; }
        else if(s=="--rir_diagnostic_csv" && i+1<argc){ A.rir_diagnostic_csv=argv[++i]; }
        else if(s=="--threshold_list" && i+1<argc){ A.fair_thresholds=argv[++i]; }
        else if(s=="--fair_prefix" && i+1<argc){ A.fair_prefix=argv[++i]; }
        else if(s=="--cnn_grid"){ int v; geti(v); if(v>=90) A.cnn_grid=v; }
        else if(s=="--cnn_channels"){ int v; geti(v); if(v>0) A.cnn_channels=v; }
        else if(s=="--cnn_ksize"){ int v; geti(v); if(v>=3) A.cnn_ksize=(v|1); }
        else if(s=="--cnn_sigma"){ double v; getd(v); if(v>0) A.cnn_sigma=v; }
        else if(s=="--f0"){ double v; getd(v); if(v>0) A.f0=v; }
        else if(s=="--cnn_rel_thr"){ double v; getd(v); if(v>0) A.cnn_rel_thr=v; }
        else if(s=="--refine_th_s"){ double v; getd(v); A.refine_th_s = v; }
        else if(s=="--refine_win_ms"){ double v; getd(v); A.refine_win_ms = v; }
        else if(s=="--w_s"){ double v; getd(v); A.w_s=v; }
        else if(s=="--pos_w"){ double v; getd(v); A.pos_w=v; }
        else if(s=="--w_cov"){ double v; getd(v); A.w_cov=v; }
        else if(s=="--w_rank"){ double v; getd(v); A.w_rank=v; }
        else if(s=="--m_rank"){ double v; getd(v); A.m_rank=v; }
        else if (s == "--feat_norm") { int v; geti(v); A.feat_norm = v; }
        else if (s == "--feat_zscore_online") { int v; geti(v); A.feat_zscore_online = v; }
        else if(s=="--w_phys"){ double v; getd(v); A.w_phys=v; }
        else if(s=="--w_phase"){ double v; getd(v); A.w_phase=v; }
        else if(s=="--w_att"){ double v; getd(v); A.w_att=v; }
        else if(s=="--emb_dim"){ int v; geti(v); A.emb_dim=v; }
        else if(s=="--w_contrast"){ double v; getd(v); A.w_contrast=v; }
        else if(s=="--w_track_emb"){ double v; getd(v); A.w_track_emb=v; }
        else if(s=="--track_emb_scale_deg"){ double v; getd(v); A.track_emb_scale_deg=v; }
        else if(s=="--train_seq_T"){ int v; geti(v); if(v>=2) A.train_seq_T=v; }
        else if(s=="--temporal_assign"){ int v; geti(v); A.temporal_assign = (v!=0); }
        else if(s=="--inertia"){ double v; getd(v); A.inertia=v; }
        else if(s=="--phys_mode"){
            if(i+1<argc){
                std::string v = argv[++i];
                if(v=="off" || v=="none")
                    A.phys_mode = PhysMode::Off;
                else if(v=="geom" || v=="geo")
                    A.phys_mode = PhysMode::Geom;
                else if(v=="phase" || v=="phi")
                    A.phys_mode = PhysMode::Phase;
                else if(v=="both" || v=="all")
                    A.phys_mode = PhysMode::Both;
                else
                    std::cerr << "[WARN] unknown --phys_mode="<<v<<", keeping default\n";
            }
        }
        else if(s=="--auto_exp"){ A.auto_exp = 1; }
        else if(s=="--quick_auto"){ A.quick_auto = 1; }
        else if(s=="--article_ablation"){ A.article_ablation = 1; }
        else if(s=="--article_generalization"){ A.article_generalization = 1; }
        else if(s=="--article_reverb"){ A.article_reverb = 1; }
        else if(s=="--article_complexity"){ A.article_complexity = 1; }
        else if(s=="--article_full"){ A.article_full = 1; A.article_ablation = A.article_generalization = A.article_reverb = A.article_complexity = 1; }
        else if(s=="--article_epochs_sweep"){ A.article_epochs_sweep = 1; }
        else if(s=="--resume"){ A.resume = 1; }
        else if(s=="--article_wphys_sweep"){ A.article_wphys_sweep = 1; }
        else if(s=="--wphys_list" && i+1<argc){ A.wphys_list = argv[++i]; }
        else if(s=="--article_wphase_sweep"){ A.article_wphase_sweep = 1; }
        else if(s=="--wphase_list" && i+1<argc){ A.wphase_list = argv[++i]; }
        else if(s=="--epochs_list" && i+1<argc){ A.epochs_list = argv[++i]; }
        else if(s=="--article_plots_only"){ A.article_plots_only = 1; }
        else if(s=="--reverb_echoes"){ int v; geti(v); A.reverb_echoes = max(0,v); }
        else if(s=="--reverb_decay"){ double v; getd(v); A.reverb_decay = max(0.0,v); }
        else if(s=="--reverb_delay_min_ms"){ double v; getd(v); A.reverb_delay_min_ms = max(0.0,v); }
        else if(s=="--reverb_delay_max_ms"){ double v; getd(v); A.reverb_delay_max_ms = max(0.0,v); }
        else if(s=="--repeats"){ int v=1; geti(v); if(v>0) A.repeats=v; }
        else if(s=="--stress_tests"){
            A.stress_tests = true;
        }
        else if(s=="--train_mode"){
            if(i+1<argc){
                std::string v = argv[++i];
                A.train_mode = parse_train_mode(v);
            }
        }
        else if(s=="--es_patience"){ int v; geti(v); if(v>0) A.es_patience = v; }
        else if(s=="--budget_sec"){ double v; getd(v); if(v>0) A.budget_sec = v; }
        else if(s=="--additional_inputs"){ A.additionalInputs = true; }
        else if(s=="--use_amp"){
            A.no_amp = false;
        }
        else if(s=="--no_amp"){
            // NEW: disable amplitude in output (direction + confidence only)
            A.no_amp = true;
        }
        else if(s.rfind("--",0)==0){
            // Unknown --option: fail loudly instead of silently ignoring, so a
            // typo in a mode/sweep name cannot launch a different large workflow.
            cerr << "[ERROR] unknown option: " << s << "\n";
            std::exit(2);
        }
    }
    if(A.nsrc_max<0) A.nsrc_max = A.slots;
    return A;
}

struct FeatShape { int pairs, bins, comps; int total()const{return pairs*bins*comps;} };

FeatShape infer_shape(const FeatConf& F){
    int maxBin = (int)floor(F.fmax * F.nfft / F.fs);
    maxBin = max(1, min(F.nfft/2, maxBin));
    // 3 cross-spectra pairs + 3 individual mic spectra (if additinal enabled), each complex (Re,Im)
    return {F.useAdditionalInputs ? 6 : 3, maxBin, 2};
}

float train_epoch(MLP& net, const Dataset& D, int batch, float lr, RNG& rng){
    vector<int> idx(D.items.size()); iota(idx.begin(), idx.end(), 0);
    shuffle(idx.begin(), idx.end(), rng.gen);
    Timer t; double t0=t.sec();
    double loss_acc=0; int seen=0; int step=0;
    for(size_t i=0;i<idx.size(); i+=batch){
        size_t jend = min(idx.size(), i+batch);
        for(size_t j=i;j<jend;j++){
            const auto& sm = D.items[idx[j]];
            array<float,2> ytrue = { (float)sm.u_gt[0][0], (float)sm.u_gt[0][1] };
            loss_acc += net.backward(sm.feat.x, ytrue, lr, ++step);
            seen++;
        }
        if(((i/batch)+1)%10==0) progress_bar(jend, idx.size(), t.sec(), "[train]");
    }
    return (float)(loss_acc/max(1,seen));
}

float train_epoch_multihead(MLP& net, const Dataset& D,
                            const MicGeom& geom, const SynthConf& S,
                            int batch, float lr, RNG& rng, int K, const Args& A){
    vector<int> idx(D.items.size()); iota(idx.begin(), idx.end(), 0);
    shuffle(idx.begin(), idx.end(), rng.gen);
    Timer t; double t0=t.sec();
    double loss_acc=0; int seen=0; int step=0;
    for(size_t i=0;i<idx.size(); i+=batch){
        size_t jend = min(idx.size(), i+batch);
        for(size_t j=i;j<jend;j++){
            const auto& sm = D.items[idx[j]];
            // якщо GT не має сили — створюємо 1.0
            vector<double> a = sm.a_gt.empty()? vector<double>(sm.u_gt.size(), 1.0) : sm.a_gt;
            // convert GT directions (double -> float) for backward_multihead()
            auto u_gt_f = u2f(sm.u_gt);

            //// --- фізичні спостереження з цього ж семплу ---
            //// беремо ті ж самі GCC-PHAT TDOA, що й у validate_multihead()
            //double tau01 = gcc_phat_tau(sm.sig[0], sm.sig[1], S.nfft, S.fs);
            //double tau02 = gcc_phat_tau(sm.sig[0], sm.sig[2], S.nfft, S.fs);
            //double tau12 = gcc_phat_tau(sm.sig[1], sm.sig[2], S.nfft, S.fs);
            //array<double,3> taus = {tau01, tau02, tau12};

            // Розмірність спектральних фіч.
            // ВАЖЛИВО: phase-physics працює на фазі спостережуваного крос-спектру (x),
            // тому нам треба знати bins/pairs для індексації.
            const int feat_pairs = A.additionalInputs ? 6 : 3;
            const double df = S.fs / (double)S.nfft;
            int feat_bins = (int)floor(A.fmax / df);
            feat_bins = std::max(2, std::min(feat_bins, S.nfft/2));

            const std::array<double,3>* taus_ptr =
                sm.true_taus.empty() ? nullptr : sm.true_taus.data();

            if(A.temporal_assign || A.w_contrast > 0.0 || A.w_track_emb > 0.0){
                // --- Temporal training: "physics of objects" (identity + inertia) ---
                const int Tseq = std::max(2, A.train_seq_T);
                const int nsrc = std::max(1, std::min(K, A.nsrc_max));
                // синтезуємо коротку послідовність із фіксованими джерелами (можуть рухатись, якщо генератор так налаштований)
                FeatConf Ftmp; Ftmp.nfft=A.nfft; Ftmp.fs=A.fs; Ftmp.fmax=A.fmax; Ftmp.scale=A.feat_scale; Ftmp.phat=A.feat_phat;
                Ftmp.feat_norm=A.feat_norm; Ftmp.feat_zscore_online=A.feat_zscore_online; Ftmp.useAdditionalInputs=A.additionalInputs;
                auto seq = make_sequence_samples(1, Tseq, geom, S, Ftmp, rng, nsrc);
            
                std::vector<int> prevSlotByGT(nsrc, -1);
                std::vector<std::vector<float>> prevEmbByGT(nsrc);
            
                for(int t=0;t<Tseq;t++){
                    const auto& smt = seq[t];
                    vector<double> a_t = smt.a_gt.empty()? vector<double>(smt.u_gt.size(), 1.0) : smt.a_gt;
                    auto u_gt_f_t = u2f(smt.u_gt);
            
                    const int feat_pairs_t = A.additionalInputs ? 6 : 3;
                    const double df_t = S.fs / (double)S.nfft;
                    int feat_bins_t = (int)floor(A.fmax / df_t);
                    feat_bins_t = std::max(2, std::min(feat_bins_t, S.nfft/2));
                    const std::array<double,3>* taus_ptr_t = smt.true_taus.empty() ? nullptr : smt.true_taus.data();
            
                    std::vector<int> matchN;
                    loss_acc += net.backward_multihead(smt.feat.x, u_gt_f_t, a_t, K, lr, ++step,
                                                       /*w_ang=*/1.5f, /*w_a=*/1.0f, /*w_s=*/(float)A.w_s,
                                                       /*w_rep=*/0.01f, /*pos_w=*/(float)A.pos_w,
                                                       /*w_cov=*/(float)A.w_cov,
                                                       /*w_rank=*/(float)A.w_rank, /*m_rank=*/(float)A.m_rank,
                                                       /*taus_obs=*/taus_ptr_t,
                                                       /*mic_pos=*/&geom.pos,
                                                       /*c=*/S.c,
                                                       /*w_phys=*/(float)A.w_phys,
                                                       /*phys_mode=*/A.phys_mode,
                                                       /*w_phase=*/(float)A.w_phase,
                                                       /*feat_pairs=*/feat_pairs_t,
                                                       /*feat_bins=*/feat_bins_t,
                                                       /*fs=*/S.fs,
                                                       /*nfft=*/S.nfft,
                                                       /*w_att=*/(float)A.w_att,
                                                       /*emb_dim=*/A.emb_dim,
                                                       /*w_contrast=*/(float)A.w_contrast,
                                                       /*prevEmbByGT=*/(A.emb_dim>0 ? &prevEmbByGT : nullptr),
                                                       /*prevSlotByGT=*/&prevSlotByGT,
                                                       /*inertia_match=*/(float)A.inertia,
                                                       /*w_track_emb_cost=*/(float)A.w_track_emb,
                                                       /*track_emb_scale_deg=*/(float)A.track_emb_scale_deg,
                                                       /*out_matchN=*/&matchN,
                                                       /*no_amp=*/A.no_amp);
            
                    // оновлюємо embedding-прототипи для наступного кадру (EWMA)
                    if(A.emb_dim > 0 && !matchN.empty()){
                        auto slots = net.forward_slots(smt.feat.x, K);
                        const float beta = 0.20f;
                        for(int gi=0; gi<(int)matchN.size() && gi<nsrc; ++gi){
                            const int kk = matchN[gi];
                            if(kk < 0 || kk >= K) continue;
                            prevSlotByGT[gi] = kk;
                            if((int)slots[kk].emb.size() != A.emb_dim) continue;
                            if((int)prevEmbByGT[gi].size() != A.emb_dim){
                                prevEmbByGT[gi] = slots[kk].emb;
                            }else{
                                float nn=0.0f;
                                for(int d=0; d<A.emb_dim; ++d){
                                    float v = (1.0f-beta)*prevEmbByGT[gi][d] + beta*slots[kk].emb[d];
                                    prevEmbByGT[gi][d] = v;
                                    nn += v*v;
                                }
                                nn = sqrtf(std::max(1e-12f, nn));
                                for(int d=0; d<A.emb_dim; ++d) prevEmbByGT[gi][d] /= nn;
                            }
                        }
                    }
                    seen++;
                }
            } else {
                loss_acc += net.backward_multihead(sm.feat.x, u_gt_f, a, K, lr, ++step,
                                                   /*w_ang=*/1.5f, /*w_a=*/1.0f, /*w_s=*/(float)A.w_s,
                                                   /*w_rep=*/0.01f, /*pos_w=*/(float)A.pos_w,
                                                   /*w_cov=*/(float)A.w_cov,
                                                   /*w_rank=*/(float)A.w_rank, /*m_rank=*/(float)A.m_rank,
                                                   /*taus_obs=*/taus_ptr,
                                                   /*mic_pos=*/&geom.pos,
                                                   /*c=*/S.c,
                                                   /*w_phys=*/(float)A.w_phys,
                                                   /*phys_mode=*/A.phys_mode,
                                                   /*w_phase=*/(float)A.w_phase,
                                                   /*feat_pairs=*/feat_pairs,
                                                   /*feat_bins=*/feat_bins,
                                                   /*fs=*/S.fs,
                                                   /*nfft=*/S.nfft,
                                                   /*w_att=*/(float)A.w_att,
                                                   /*emb_dim=*/A.emb_dim,
                                                   /*w_contrast=*/(float)A.w_contrast,
                                                   /*prevEmbByGT=*/nullptr,
                                                   /*prevSlotByGT=*/nullptr,
                                                   /*inertia_match=*/0.0f,
                                                   /*w_track_emb_cost=*/0.0f,
                                                   /*track_emb_scale_deg=*/30.0f,
                                                   /*out_matchN=*/nullptr,
                                                   /*no_amp=*/A.no_amp);
                seen++;
            }
        }
        if(((i/batch)+1)%10==0) progress_bar(jend, idx.size(), t.sec(), "[train/mh]");
    }
    progress_done(t.sec(), "[train/mh]");
    return (float)(loss_acc/max(1,seen));
}

float train_epoch(CTM& net, const Dataset& D, int batch, float lr, RNG& rng){
    vector<int> idx(D.items.size()); iota(idx.begin(), idx.end(), 0);
    shuffle(idx.begin(), idx.end(), rng.gen);
    Timer t; double t0=t.sec();
    double loss_acc=0; int seen=0; int step=0;
    for(size_t i=0;i<idx.size(); i+=batch){
        size_t jend = min(idx.size(), i+batch);
        for(size_t j=i;j<jend;j++){
            const auto& sm = D.items[idx[j]];
            array<float,2> ytrue = { (float)sm.u_gt[0][0], (float)sm.u_gt[0][1] };
            loss_acc += net.backward(sm.feat.x, ytrue, lr, ++step);
            seen++;
        }
        if(((i/batch)+1)%10==0) progress_bar(jend, idx.size(), t.sec(), "[train-ctm]");
    }
    return (float)(loss_acc/max(1,seen));
}


struct ValStats {
    std::vector<double> err_hist; // all per-sample matched angular errors (for histograms)
    std::vector<double> conf_hist; // per-sample confidence s_k of the matched slot (parallel to err_hist)
    std::vector<double> amp_pred_hist, amp_gt_hist; // predicted vs true source amplitude (TP matches)
    double mae_deg_mlp=0, mae_deg_ctm=0, mae_deg_gcc=0; int n=0; int agree=0;
    // multi-head
    double mae_deg_mh=0; int tp=0, fp=0, fn=0; // thresholded TP-matched MAE and detection counts
    // додаткові метрики для multi-head
    double mae_deg_mh_best=0; // unthresholded optimal one-to-one matched MAE (diagnostic localization)
    double mae_deg_mh_top=0;  // top-s MAE: слот з max s vs найближчий GT
    double acc_rate=0;        // acceptance rate: частка семплів із >=1 предиктом вище порогу
    double count_acc=0;       // source-count accuracy: predicted count equals true Nsrc
    double med_deg_mh=0;      // поки що = mae_deg_mh (нема пер-семпл масиву)
    double med_deg_mlp=0;     // поки що = mae_deg_mlp
    double amp_mae=0;         // MAE по амплітуді (multi-head)
    // Correct penalized MAE (FN-penalized, NOT GOSPA — false positives are not
    // penalized here; they are captured by precision/F1): (sum_TP|dtheta|+90*FN)/N_GT,
    // computed from the THRESHOLDED true positives (not the tol=180 matching).
    double pmae_tp=0;
    // Multi-threshold detection metrics: index 0->5deg, 1->10deg, 2->30deg.
    int    tp_at[3]={0,0,0}, fp_at[3]={0,0,0}, fn_at[3]={0,0,0};
    double mae_tp_at[3]={0,0,0}; // sum of matched TP angles at each tolerance
};

struct AngleMatch {
    int pred = -1;
    int gt = -1;
    double angle_deg = 0.0;
};

static std::vector<AngleMatch> greedy_angle_matches(const std::vector<std::array<double,2>>& preds,
                                                    const std::vector<std::array<double,2>>& gts,
                                                    double max_angle_deg=180.0)
{
    struct Pair { int p; int g; double a; };
    std::vector<Pair> pairs;
    pairs.reserve(preds.size() * gts.size());
    for(int p=0; p<(int)preds.size(); ++p){
        if(!std::isfinite(preds[p][0]) || !std::isfinite(preds[p][1])) continue;
        for(int g=0; g<(int)gts.size(); ++g){
            double dot = preds[p][0]*gts[g][0] + preds[p][1]*gts[g][1];
            pairs.push_back({p, g, angle_deg_safe(dot)});
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b){ return a.a < b.a; });

    std::vector<int> usedP(preds.size(), 0), usedG(gts.size(), 0);
    std::vector<AngleMatch> out;
    out.reserve(std::min(preds.size(), gts.size()));
    for(const auto& pr : pairs){
        if(pr.a > max_angle_deg) break;
        if(usedP[pr.p] || usedG[pr.g]) continue;
        usedP[pr.p] = 1;
        usedG[pr.g] = 1;
        out.push_back({pr.p, pr.g, pr.a});
        if(out.size() >= std::min(preds.size(), gts.size())) break;
    }
    return out;
}

static double mean_angle_of_matches(const std::vector<AngleMatch>& matches){
    if(matches.empty()) return std::numeric_limits<double>::quiet_NaN();
    double s=0.0;
    for(const auto& m: matches) s += m.angle_deg;
    return s / (double)matches.size();
}

// Exhaustive optimal one-to-one assignment (minimizes total matched angle),
// used at evaluation. For K<=3 the permutation set is tiny (<=6), so this is
// cheap and removes any dependence of the metrics on greedy matching order.
// Falls back to greedy for larger sizes.
static std::vector<AngleMatch> optimal_angle_matches(const std::vector<std::array<double,2>>& preds,
                                                     const std::vector<std::array<double,2>>& gts,
                                                     double max_angle_deg=180.0)
{
    const int np=(int)preds.size(), ng=(int)gts.size();
    if(np==0 || ng==0) return {};
    if(np>6 || ng>6) return greedy_angle_matches(preds,gts,max_angle_deg);
    std::vector<std::vector<double>> cost(np, std::vector<double>(ng, 1e9));
    for(int p=0;p<np;++p){
        if(!std::isfinite(preds[p][0])||!std::isfinite(preds[p][1])) continue;
        for(int g=0;g<ng;++g){
            double dot=preds[p][0]*gts[g][0]+preds[p][1]*gts[g][1];
            cost[p][g]=angle_deg_safe(dot);
        }
    }
    // Enumerate all injective assignments by permuting the LARGER index set, so
    // that when there are more predictions than sources (or vice versa) every
    // ground-truth source can still be paired with any prediction. Score = number
    // of in-tolerance matches first (maximize), then total matched angle (minimize).
    const int n = std::max(np, ng);
    std::vector<int> perm(n); for(int i=0;i<n;++i) perm[i]=i;
    int bestMatches=-1; double bestAngle=1e18; std::vector<AngleMatch> bestM;
    do{
        int matches=0; double ang=0.0; std::vector<AngleMatch> cur;
        // perm maps position i -> perm[i]; we pair pred index with gt index by
        // walking min(np,ng) positions, treating perm as pred->gt when np>=ng
        // and gt->pred otherwise.
        for(int i=0;i<n;++i){
            int p,g;
            if(np>=ng){ p=i; g=perm[i]; }
            else       { g=i; p=perm[i]; }
            if(p>=np || g>=ng) continue;
            double a=cost[p][g];
            if(a<=max_angle_deg){ matches++; ang+=a; cur.push_back({p,g,a}); }
        }
        if(matches>bestMatches || (matches==bestMatches && ang<bestAngle)){
            bestMatches=matches; bestAngle=ang; bestM=cur;
        }
    } while(std::next_permutation(perm.begin(),perm.end()));
    return bestM;
}

ValStats validate(const MLP& net_mlp, const Dataset& D, const MicGeom& geom, const FeatConf& F, const SynthConf& S, const CTM* net_ctm=nullptr){
    Timer t; ValStats st; st.n = (int)D.items.size();
    int N=F.nfft;
    for(size_t i=0;i<D.items.size();++i){
        const auto& sm = D.items[i];
        // MLP
        auto yml = net_mlp.forward(sm.feat.x);
        array<double,2> u_mlp = { yml[0], yml[1] };
        // CTM (optional)
        array<double,2> u_ctm = {0,0};
        if(net_ctm){
            auto yct = net_ctm->forward(sm.feat.x);
            u_ctm = { yct[0], yct[1] };
        }
        // GCC
        double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], N, F.fs);
        double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], N, F.fs);
        double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], N, F.fs);
        auto u_gcc = direction_from_taus(geom, S.c, tau12, tau13, tau23);
        auto u_gt = array<double,2>{ sm.u_gt[0][0], sm.u_gt[0][1] };
        auto ang = [&](array<double,2> a, array<double,2> b){
            double c = max(-1.0, min(1.0, dot2(a,b)));
            return angle_deg_safe(c);
        };
        st.mae_deg_mlp += ang(u_mlp, u_gt);
        if(net_ctm) st.mae_deg_ctm += ang(u_ctm, u_gt);
        st.mae_deg_gcc += ang(u_gcc, u_gt);
        if(ang(u_mlp,u_gcc)<10.0) st.agree++;
        if((i+1)%max<size_t>(1,D.items.size()/50)==0) progress_bar(i, D.items.size(), t.sec(), "[validate]");
    }
    // усереднити
    st.mae_deg_mlp/=max(1,st.n);
    if(net_ctm) st.mae_deg_ctm/=max(1,st.n);
    st.mae_deg_gcc/=max(1,st.n);
    st.med_deg_mlp = st.mae_deg_mlp; // у нас немає вибірки для справжньої медіани
    return st;
}

// Валідація multi-head (із порогом впевненості th_s)
ValStats validate_multihead(const MLP& net, const Dataset& D, const MicGeom& geom, const FeatConf& F, const SynthConf& S, int K, double th_s, double tol_deg=5.0){
    ValStats st; st.n=(int)D.items.size();
    // тотали для thresholded TP-matched MAE та unthresholded one-to-one MAE
    double mae_sum_matched = 0.0; int tp_sum = 0;
    double mae_sum_best = 0.0;    int best_cnt = 0;
    std::vector<double> all_best_err; // for a true median of the SAME set as mae_deg_mh_best
    std::vector<double> all_best_conf; // confidence s_k parallel to all_best_err
    double mae_sum_top  = 0.0;    int top_cnt  = 0;
    int acc_samples = 0;
    int count_ok_samples = 0;
    double amp_err_sum = 0.0; int amp_err_cnt = 0;
    Timer tv_prog;
    for(size_t ii=0; ii<D.items.size(); ++ii){
        const auto& sm = D.items[ii];
        auto slots = net.forward_slots(sm.feat.x, K);
        if((int)slots.size() < K) K = (int)slots.size();
        if(K <= 0) continue;

        // Optional inference-time refinement: for each confident slot,
        // run GCC-PHAT but constrain peak search near expected taus from the slot direction.
        if(g_refine_gcc){
            double th_ref = (g_refine_th_s >= 0.0 ? g_refine_th_s : th_s);
            double win_s = max(0.1, g_refine_win_ms) * 1e-3;
            for(int k=0;k<K;k++){
                if(slots[k].s < (float)th_ref) continue;
                array<double,2> u0 = { (double)slots[k].u[0], (double)slots[k].u[1] };
                auto uR = refine_dir_gcc_window(geom, S.c, sm.sig[0], sm.sig[1], sm.sig[2], F.nfft, F.fs, u0, win_s);
                slots[k].u[0] = (float)uR[0];
                slots[k].u[1] = (float)uR[1];
            }
        }

        // top-s: індекс слоту з максимальним s (без порога)
        int k_top = 0;
        for(int k=1;k<K;k++) if(slots[k].s > slots[k_top].s) k_top = k;

        // відфільтрувати за порогом впевненості
        vector<int> pred_idx; pred_idx.reserve(K);
        for(int k=0;k<K;k++) if(slots[k].s >= (float)th_s) pred_idx.push_back(k);
        if(!pred_idx.empty()) acc_samples++;

        const int N = (int)sm.u_gt.size();
        if((int)pred_idx.size() == N) count_ok_samples++;
        // Thresholded optimal one-to-one matching. TP зараховується тільки
        // якщо кутова помилка не перевищує tol_deg. Інакше prediction лишається FP,
        // а GT лишається FN. Evaluation matching — exhaustive optimal (optimal_angle_matches).
        std::vector<std::array<double,2>> pred_dirs;
        std::vector<int> pred_slot;
        pred_dirs.reserve(pred_idx.size());
        pred_slot.reserve(pred_idx.size());
        for(int k: pred_idx){
            pred_dirs.push_back({(double)slots[k].u[0], (double)slots[k].u[1]});
            pred_slot.push_back(k);
        }
        auto tp_matches = optimal_angle_matches(pred_dirs, sm.u_gt, tol_deg);
        int TP=(int)tp_matches.size();
        double mae_matched_local=0.0;
        for(const auto& m : tp_matches){
            mae_matched_local += m.angle_deg;
            int k = pred_slot[m.pred];
            float a_pred = slots[k].a;
            float a_true = (m.gt < (int)sm.a_gt.size()) ? (float)sm.a_gt[m.gt] : 1.0f;
            amp_err_sum += fabsf(a_pred - a_true);
            amp_err_cnt++;
            st.amp_pred_hist.push_back((double)a_pred);
            st.amp_gt_hist.push_back((double)a_true);
        }
        int P=(int)pred_idx.size();
        int FN = N - TP;
        int FP = P - TP;
        st.tp += TP; st.fp += max(0,FP); st.fn += max(0,FN);
        mae_sum_matched += mae_matched_local;
        tp_sum += TP;

        // Multi-threshold detection metrics (5/10/30 deg), optimal assignment.
        {
            const double tols[3] = {5.0, 10.0, 30.0};
            for(int ti=0; ti<3; ++ti){
                auto mm = optimal_angle_matches(pred_dirs, sm.u_gt, tols[ti]);
                int tp2=(int)mm.size();
                double es=0.0; for(const auto& m:mm) es+=m.angle_deg;
                st.tp_at[ti]+=tp2; st.fp_at[ti]+=max(0,P-tp2);
                st.fn_at[ti]+=max(0,N-tp2); st.mae_tp_at[ti]+=es;
            }
        }

        // Top-s MAE: топ-слот (max s) порівнюємо з найближчим GT
        // (у multi-source топ-слот може відповідати будь-якому джерелу)
        {
            double bestAngTop = 1e9;
            for(int i=0;i<N;i++){
                double dot = slots[k_top].u[0]*sm.u_gt[i][0] + slots[k_top].u[1]*sm.u_gt[i][1];
                dot = max(-1.0, min(1.0, dot));
                double ang = angle_deg_safe(dot);
                if(ang < bestAngTop) bestAngTop = ang;
            }
            if(std::isfinite(bestAngTop)){
                mae_sum_top += bestAngTop;
                top_cnt++;
            }
        }

        // Unthresholded localization MAE: optimal one-to-one matching між усіма слотами
        // і GT без confidence threshold. На відміну від старого closest-slot-per-GT,
        // один слот не може пояснити кілька джерел одночасно.
        {
            std::vector<std::array<double,2>> all_dirs;
            all_dirs.reserve(K);
            for(int k=0;k<K;k++) all_dirs.push_back({(double)slots[k].u[0], (double)slots[k].u[1]});
            auto all_matches = optimal_angle_matches(all_dirs, sm.u_gt, 180.0);
            for(const auto& m : all_matches){
                mae_sum_best += m.angle_deg;
                best_cnt++;
                all_best_err.push_back(m.angle_deg); // same population as reported MAE
                all_best_conf.push_back(m.pred>=0 && m.pred<(int)slots.size() ? (double)slots[m.pred].s : 0.0);
            }
        }

        // NOTE: Do not compute GCC inside neural validation here.
        // GCC is evaluated separately by validate_gcc_multisource().
        // Keeping it here doubled validation time and, on some MinGW builds with
        // -ffast-math, caused silent termination inside the FFT/GCC path.

        if(D.items.size() >= 1000 && ((ii+1) % std::max<size_t>(1, D.items.size()/20) == 0))
            progress_bar(ii, D.items.size(), tv_prog.sec(), "[val/mh]");
    }
    if(D.items.size() >= 1000) progress_done(tv_prog.sec(), "[val/mh]");

    // агрегування
    st.mae_deg_mh      = (tp_sum>0)? (mae_sum_matched / tp_sum) : 0.0;
    st.mae_deg_mh_best = (best_cnt>0)? (mae_sum_best / best_cnt) : 0.0;
    st.mae_deg_mh_top  = (top_cnt>0)? (mae_sum_top  / top_cnt ) : 0.0;
    st.mae_deg_gcc    /= max(1,st.n);
    st.acc_rate        = (double)acc_samples / max(1,st.n);
    st.count_acc       = (double)count_ok_samples / max(1,st.n);
    // True MEDIAN of the SAME unthresholded matched-error population used for the
    // reported (mean) MAE, so mae_deg and medae_deg are the mean and median of one
    // sample rather than of two different sets.
    if(!all_best_err.empty()){
        std::sort(all_best_err.begin(), all_best_err.end());
        size_t n=all_best_err.size();
        st.med_deg_mh = (n%2)? all_best_err[n/2]
                             : 0.5*(all_best_err[n/2-1]+all_best_err[n/2]);
    } else st.med_deg_mh = 0.0;
    st.err_hist = all_best_err; // export for histogram
    st.conf_hist = all_best_conf;
    // Amplitude MAE is meaningless when the amplitude head is disabled (a_k≡1):
    // it would only measure the error of a constant baseline, not the model.
    st.amp_mae    = net.no_amp_ ? std::numeric_limits<double>::quiet_NaN()
                                : ((amp_err_cnt>0) ? (amp_err_sum / (double)amp_err_cnt) : 0.0);

    // Correct FN-penalized MAE from THRESHOLDED true positives (not GOSPA):
    // (sum_TP |dtheta| + 90*FN) / N_GT, at the primary tolerance tol_deg.
    {
        long N_GT = (long)st.tp + (long)st.fn;
        st.pmae_tp = (N_GT>0) ? (mae_sum_matched + 90.0*(double)st.fn) / (double)N_GT : 0.0;
    }
    return st;
}

struct SeqSlotStats{
    double seq_mae_deg = 0.0;       // MAE по назначеним (GT↔slot) парам
    double slot_switch_rate = 0.0;  // частка зміни слоту між кадрами
    double slot_stability = 0.0;    // 1 - slot_switch_rate
};

// Оцінка стабільності слотів у часі.
// Беремо seq_count послідовностей довжини T з фіксованими GT-джерелами.
// На кожному кадрі робимо Hungarian assignment (GT→slots) з невеликою інерцією,
// рахуємо MAE та частоту перемикань слоту для кожного GT-джерела.
static SeqSlotStats validate_multihead_sequence(const MLP& net,
                                               int seq_count, int T,
                                               const MicGeom& geom, SynthConf S, const FeatConf& F,
                                               RNG& rng, int nsrc, int K,
                                               double th_s, double inertia=0.7, double tol_deg=30.0,
                                               int emb_dim=0, double w_track_emb=0.0, double track_emb_scale_deg=30.0,
                                               const std::vector<Sample>* seq_override=nullptr){
    SeqSlotStats out;
    if(seq_count<=0 || T<=1 || nsrc<=0 || K<=0) return out;
    if(nsrc> K) nsrc = K;
    // clamp inertia
    inertia = std::max(0.0, std::min(1.0, inertia));
    const double switch_penalty = (1.0 - inertia) * 0.0 + inertia * 15.0; // градуси штрафу за зміну слоту (чим більше inertia, тим більший штраф)

    std::vector<Sample> seq_local;
    const std::vector<Sample>* seq_ptr = seq_override;
    if(!seq_ptr){
        seq_local = make_sequence_samples(seq_count, T, geom, S, F, rng, nsrc);
        seq_ptr = &seq_local;
    }
    const auto& seq = *seq_ptr;

    if((int)seq.size() != seq_count*T) return out;

    auto ang = [&](const std::array<double,2>& a, const std::array<double,2>& b){
        double c = std::max(-1.0, std::min(1.0, dot2(a,b)));
        return angle_deg_safe(c);
    };

    double mae_sum = 0.0; int mae_cnt = 0;
    int switches = 0;
    int total_steps = nsrc * (T-1);

    for(int q=0;q<seq_count;q++){
        // prev assignment per GT source: slot id [0..K-1]
        std::vector<int> prev(nsrc, -1);
        // optional identity state per GT (head-embedding), updated with EWMA
        std::vector<std::vector<float>> prevEmb(nsrc);
        std::vector<char> hasEmb(nsrc, 0);

        for(int t=0;t<T;t++){
            const auto& sm = seq[q*T + t];
            auto slots = net.forward_slots(sm.feat.x, K, /*no_amp*/false);

            // build cost matrix nsrc x nsrc (we'll use first nsrc slots for assignment if K>nsrc by picking best nsrc by confidence)
            // pick candidate slot indices: top-nsrc by s
            std::vector<int> cand(K);
            for(int k=0;k<K;k++) cand[k]=k;
            std::sort(cand.begin(), cand.end(), [&](int a, int b){ return slots[a].s > slots[b].s; });
            if((int)cand.size()>nsrc) cand.resize(nsrc);

            int n = std::min<int>(nsrc, std::min<int>((int)sm.u_gt.size(), (int)cand.size()));
            if(n <= 0) continue;
            std::vector<std::vector<double>> cost(n, std::vector<double>(n, 0.0));
            for(int i=0;i<n;i++){
                std::array<double,2> ugt = { sm.u_gt[i][0], sm.u_gt[i][1] };
                for(int j=0;j<n;j++){
                    int k = cand[j];
                    std::array<double,2> up = { (double)slots[k].u[0], (double)slots[k].u[1] };
                    double a = ang(up, ugt);
                    // reject явно погані слоти: якщо s дуже малий — великий штраф
                    if(slots[k].s < th_s) a += 45.0;
                    // identity/inertia: if we have a running embedding prototype for this GT,
                    // penalize dissimilar embeddings to keep the same source in the same slot.
                    if(emb_dim > 0 && w_track_emb > 0.0 && hasEmb[i]){
                        const auto& e = slots[k].emb;
                        if((int)e.size() == emb_dim && (int)prevEmb[i].size() == emb_dim){
                            float dot=0.0f;
                            for(int d=0; d<emb_dim; ++d) dot += e[d]*prevEmb[i][d];
                            dot = std::max(-1.0f, std::min(1.0f, dot));
                            // convert embedding dissimilarity (1-dot) into "degree-like" cost
                            a += w_track_emb * track_emb_scale_deg * (1.0 - (double)dot);
                        }
                    }
                    // інерція: штраф якщо змінився слот порівняно з попереднім кадром
                    if(prev[i] >= 0 && prev[i] != k) a += switch_penalty;
                    cost[i][j] = a;
                }
            }
            auto assign = hungarian_min_cost(cost); // size n, values in [0..n-1]
            // assign[i] = j (index in cand)
            for(int i=0;i<n;i++){
                int j = assign[i];
                int k = cand[j];
                std::array<double,2> ugt = { sm.u_gt[i][0], sm.u_gt[i][1] };
                std::array<double,2> up  = { (double)slots[k].u[0], (double)slots[k].u[1] };
                double a = ang(up, ugt);
                if(a <= tol_deg){
                    mae_sum += a;
                    mae_cnt++;
                }
                if(t>0 && prev[i] >= 0 && prev[i] != k) switches++;
                // update identity prototype embedding for this GT (EWMA in embedding space)
                if(emb_dim > 0 && (int)slots[k].emb.size() == emb_dim){
                    const float beta = 0.20f; // швидкість адаптації прототипу
                    if(!hasEmb[i] || (int)prevEmb[i].size()!=emb_dim){
                        prevEmb[i] = slots[k].emb;
                        hasEmb[i] = 1;
                    }else{
                        float nn=0.0f;
                        for(int d=0; d<emb_dim; ++d){
                            float v = (1.0f-beta)*prevEmb[i][d] + beta*slots[k].emb[d];
                            prevEmb[i][d] = v;
                            nn += v*v;
                        }
                        nn = sqrtf(std::max(1e-12f, nn));
                        for(int d=0; d<emb_dim; ++d) prevEmb[i][d] /= nn;
                    }
                }
                prev[i] = k;
            }
        }
    }

    out.seq_mae_deg = (mae_cnt>0)? (mae_sum/mae_cnt) : 0.0;
    out.slot_switch_rate = (total_steps>0)? ((double)switches / (double)(seq_count*total_steps)) : 0.0;
    out.slot_stability = 1.0 - out.slot_switch_rate;
    return out;
}

// ---------- Final moving source sweep + SVG plot ----------
// az_top  — кут слоту з максимальним s (top-s)
// az_best — кут слоту, найближчого до GT (MH(best), без порогу)
struct TracePt { double t; double az_gt; double az_top; double az_best; double az_gcc; double az_ctm; };

// Додатковий графік: абсолютні помилки (|az_model - az_gt|), градуси
void save_svg_errors(const string& path, const vector<TracePt>& T){
    if(T.empty()) return;
    double t0=T.front().t, t1=T.back().t;
    auto err = [&](auto f){
        vector<double> e; e.reserve(T.size());
        for(const auto& p: T){
            double v=f(p);
            if(std::isfinite(v)) e.push_back(ang_diff_deg(v, p.az_gt));
            else                 e.push_back(std::numeric_limits<double>::quiet_NaN());
        }
        return e;
    };
    // Показуємо і top-s, і best-GT (у one-head це одна й та сама крива)
    auto e_top  = err([](const TracePt& p){ return p.az_top;  });
    auto e_best = err([](const TracePt& p){ return p.az_best; });
    auto e_gcc  = err([](const TracePt& p){ return p.az_gcc;  });
    auto e_ctm  = err([](const TracePt& p){ return p.az_ctm;  });
    auto vmax = [](const vector<double>& v){ double m=0; for(double x: v) if(std::isfinite(x)) m=max(m,x); return m; };
    double emax = max({1e-6, vmax(e_top), vmax(e_best), vmax(e_gcc), vmax(e_ctm)});
    emax = ceil(emax/5.0)*5.0;
    int W=1000, H=400, pad=50;
    auto mapx=[&](double t){ return pad + (int)((t - t0)/(t1-t0) * (W-2*pad)); };
    auto mapy=[&](double a){ return H-pad - (int)((a-0.0)/(emax)*(H-2*pad)); };
    auto mkpoly=[&](const vector<double>& E){
        string s; bool started=false;
        for(size_t i=0;i<E.size();++i){
            if(!std::isfinite(E[i])) continue; // пропускаємо прогалини
            int x=mapx(T[i].t), y=mapy(E[i]);
            s += (started? "L " : "M "); started=true;
            s += to_string(x); s+=' '; s+=to_string(y); s+=' ';
        }
        if(!started) s=""; // все NaN → не малюємо
        return s;
    };
    ofstream f(path);
    f<<"<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f<<"<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
    f<<"<line x1='"<<pad<<"' y1='"<<H-pad<<"' x2='"<<(W-pad)<<"' y2='"<<H-pad<<"' stroke='black'/>\n";
    f<<"<line x1='"<<pad<<"' y1='"<<pad<<"' x2='"<<pad<<"' y2='"<<(H-pad)<<"' stroke='black'/>\n";
    f<<"<text x='"<<(W/2)<<"' y='20' font-size='14' text-anchor='middle'>Absolute azimuth error (deg)</text>\n";
    string pTO = mkpoly(e_top);
    string pBS = mkpoly(e_best);
    string pGC = mkpoly(e_gcc);
    string pCT = mkpoly(e_ctm);
    if(!pTO.empty()) f<<"<path d='"<<pTO<<"' fill='none' stroke='blue'   stroke-width='1.5'/>\n";
    if(!pBS.empty()) f<<"<path d='"<<pBS<<"' fill='none' stroke='purple' stroke-width='1.5' stroke-dasharray='5,4'/>\n";
    if(!pGC.empty()) f<<"<path d='"<<pGC<<"' fill='none' stroke='red'    stroke-width='1.5'/>\n";
    if(!pCT.empty()) f<<"<path d='"<<pCT<<"' fill='none' stroke='green'  stroke-width='1.5'/>\n";
    int lx = W - pad - 180, ly = pad + 15, dy = 17;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='blue'>TOP (max s)</text>\n"; ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='purple'>BEST (nearest GT)</text>\n"; ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='red'>|GCC - GT|</text>\n";  ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='green'>|CTM - GT|</text>\n";
    f<<"</svg>\n";
}
void save_svg(const string& path, const vector<TracePt>& T){
    if(T.empty()) return;
    double t0=T.front().t, t1=T.back().t;
    double amin=-180, amax=180;
    int W=1000, H=400, pad=50;
    auto mapx=[&](double t){ return pad + (int)((t - t0)/(t1-t0) * (W-2*pad)); };
    auto mapy=[&](double a){ return H-pad - (int)((a-amin)/(amax-amin)*(H-2*pad)); };
    auto mkpoly=[&](auto accessor){
        string s="M ";
        for(size_t i=0;i<T.size();++i){
            int x=mapx(T[i].t), y=mapy(accessor(T[i]));
            s+=to_string(x); s+=' '; s+=to_string(y); s+=' ';
            s+= (i+1<T.size()? "L " : "");
        }
        return s;
    };
    ofstream f(path);
    f<<"<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f<<"<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
    // axes
    f<<"<line x1='"<<pad<<"' y1='"<<H-pad<<"' x2='"<<(W-pad)<<"' y2='"<<H-pad<<"' stroke='black'/>\n";
    f<<"<line x1='"<<pad<<"' y1='"<<pad<<"' x2='"<<pad<<"' y2='"<<(H-pad)<<"' stroke='black'/>\n";
    // labels
    f<<"<text x='"<<(W/2)<<"' y='20' font-size='14' text-anchor='middle'>Azimuth vs time (deg)</text>\n";
    // polylines
    string pGT = mkpoly([&](const TracePt& P){ return P.az_gt; });
    string pTOP = mkpoly([&](const TracePt& P){ return P.az_top;  });
    string pBST = mkpoly([&](const TracePt& P){ return P.az_best; });
    string pGC = mkpoly([&](const TracePt& P){ return P.az_gcc; });
    string pCT = mkpoly([&](const TracePt& P){ return P.az_ctm; });
    f<<"<path d='"<<pGT<<"' fill='none' stroke='black' stroke-width='2'/>\n";
    f<<"<path d='"<<pTOP<<"' fill='none' stroke='blue'  stroke-width='1.5'/>\n";      // top-s
    f<<"<path d='"<<pBST<<"' fill='none' stroke='purple' stroke-width='1.5'/>\n";     // MH(best)
    f<<"<path d='"<<pGC<<"' fill='none' stroke='red' stroke-width='1.5'/>\n";
    f<<"<path d='"<<pCT<<"' fill='none' stroke='green' stroke-width='1.5'/>\n";
    // legend
    int lx = W - pad - 160, ly = pad + 15, dy = 17;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12'>GT</text>\n";            ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='blue'>MLP top-s</text>\n"; ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='purple'>MLP MH(best)</text>\n"; ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='red'>GCC</text>\n";  ly+=dy;
    f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='green'>CTM</text>\n";
    f<<"</svg>\n";
}

// Профілі руху джерела: лінійний, з прискоренням, зі зміною напряму
enum class MotionProfile { LINEAR, ACCEL, TURNS };

// simulate moving source and compare (MLP + optional CTM) з різними профілями руху
template<typename CTM_T>
vector<TracePt> moving_sweep(const MLP& net, const CTM_T* ctm,
                             const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                             double dur_s, RNG& rng, MotionProfile prof = MotionProfile::LINEAR,
                             int K_slots = 3){
    int steps = (int)floor(dur_s * (S.fs / F.nfft)); steps = max(20, steps);
    vector<TracePt> tr; tr.reserve(steps);
    // Параметри руху
    double az0 = -120.0 * PI/180.0;
    double az1 = +120.0 * PI/180.0;
    double w0  = (az1-az0)/dur_s;   // базова кутова швидкість для LINEAR
    double alpha = 2.0*w0/dur_s;    // кутове прискорення для ACCEL (прискорення під кінець)
    for(int k=0;k<steps;k++){
        double t = (double)k/steps * dur_s;
        double az;
        if(prof==MotionProfile::LINEAR){
            az = az0 + (az1-az0) * (double)k/(steps-1);
        }else if(prof==MotionProfile::ACCEL){
            // азимут з прискоренням: az(t) = az0 + w0*t + 0.5*alpha*t^2, але нормуємо в діапазон [az0,az1]
            az = az0 + w0*t + 0.5*alpha*t*t;
            az = max(az0, min(az1, az));
        }else{ // TURNS: зигзаг — кожну чверть часу розворот знаку швидкості
            double seg = dur_s/4.0;
            int ph = (int)floor(t/seg);
            double dir = (ph%2==0? +1.0 : -1.0);
            double tt = t - ph*seg;
            double az_min = -150.0*PI/180.0, az_max = +150.0*PI/180.0;
            double span = az_max-az_min;
            double local = (tt/seg)*span;
            az = (dir>0? (az_min + local) : (az_max - local));
        }
        // GT-напрям на цьому кроці
        array<double,2> u = unit_from_angle(az);
        // synth one with fixed az
        // Reuse synth_one but override az: quick inline variant
        int N = (int)F.nfft;
        vector<double> src = gen_source_signal(N, S.fs, rng, S.f0);
        vector<vector<double>> sig(3, vector<double>(N,0.0));
        for(int i=0;i<3;i++){
            array<double,2> r = {geom.pos[i][0], geom.pos[i][1]};
            double tau = - (r[0]*u[0]+r[1]*u[1]) / S.c;
            double ds = tau * S.fs;
            apply_delay_add(sig[i], src, ds, 1.0);
            // noise
            double p=0; for(double v: sig[i]) p+=v*v; p/=max(1,N);
            double snr = pow(10.0, S.snr_db/10.0);
            double noise_var = (p>0? p/snr : 1.0/snr);
            for(int n=0;n<N;n++) sig[i][n] += sqrt(noise_var) * rng.norm();
        }
        Features feat = crossspectra_features(sig, F);

        // ------ ONE-HEAD SAFE / MULTI-HEAD ------
        array<double,2> u_top = {NAN,NAN};
        array<double,2> u_best= {NAN,NAN};
        if (net.out >= 4 && K_slots > 0) {
        // MLP multi-head: беремо всі K слоти → і top-s, і best-GT
        auto slots = net.forward_slots(feat.x, K_slots);
        
        // top-s
        int k_top = -1; float s_top = -1.f;
        for(int k2=0;k2<(int)slots.size();++k2){ if(slots[k2].s > s_top){ s_top=slots[k2].s; k_top=k2; } }
        if (k_top >= 0) u_top = { slots[k_top].u[0], slots[k_top].u[1] };
        // best-GT (найближчий до GT за кутом, без порогу — як у validate_multihead)
        int k_best=-1; double ang_best=1e9;
        for(int k2=0;k2<(int)slots.size();++k2){
            double dot = slots[k2].u[0]*u[0] + slots[k2].u[1]*u[1];
            dot = std::max(-1.0, std::min(1.0, dot));
            double ang = acos(dot);
            if(ang < ang_best){ ang_best=ang; k_best=k2; }
        }
        u_best = (k_best>=0? array<double,2>{ slots[k_best].u[0], slots[k_best].u[1] } : array<double,2>{NAN,NAN});
        } else {
            // ONE-HEAD: є лише один вихід → він одночасно і top-s, і "best"
            auto y = net.forward(feat.x);
            u_top  = { y[0], y[1] };
            u_best = u_top;
        }

        array<double,2> u_ctm = {NAN, NAN};
        if(ctm){
            auto y2 = ctm->forward(feat.x);
            u_ctm = { y2[0], y2[1] };
        }
        // GCC
        double tau12 = gcc_phat_tau(sig[0], sig[1], F.nfft, F.fs);
        double tau13 = gcc_phat_tau(sig[0], sig[2], F.nfft, F.fs);
        double tau23 = gcc_phat_tau(sig[1], sig[2], F.nfft, F.fs);
        auto u_gcc = direction_from_taus(geom, S.c, tau12, tau13, tau23);

        tr.push_back({
            t,
            angle_from_unit(u)*180.0/PI,
            (std::isnan(u_top[0])  ? NAN : angle_from_unit(u_top)*180.0/PI),   // az_top  (top-s)
            (std::isnan(u_best[0]) ? NAN : angle_from_unit(u_best)*180.0/PI),  // az_best (MH(best))
            angle_from_unit(u_gcc)*180.0/PI,
            (std::isnan(u_ctm[0])  ? NAN : angle_from_unit(u_ctm)*180.0/PI)
        });
    }
    return tr;
}

// ---------- Multi-source control sweep & SVG ----------
struct TracePtMulti {
    double t;
    vector<double> az_gts;     // усі GT азимути на кроці
    vector<double> az_slots;   // усі слоти мережі (без/з порогом — за вибором)
};

// простий сценарій: на кожному кроці 1..K джерел, рівномірно розкладені на дузі, повільний зсув
static vector<TracePtMulti> moving_sweep_multi(const MLP& net,
                                               const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                                               double dur_s, RNG& rng, int K, double th_s){
    int steps = (int)floor(dur_s * (S.fs / F.nfft)); steps = max(20, steps);
    vector<TracePtMulti> tr; tr.reserve(steps);
    for(int k=0;k<steps;k++){
        double t = (double)k/steps * dur_s;
        // число джерел 1..K
        int N = 1 + (k % K);
        // центр дуги повільно повзе
        double center = -120.0*PI/180.0 + (240.0*PI/180.0) * ((double)k/(steps-1));
        double span   = 60.0*PI/180.0; // розкидаємо в межах ±30°
        vector<array<double,2>> Ugt;
        vector<double> Agt;
        vector<vector<double>> sig(3, vector<double>(S.nsamp,0.0));
        for(int i=0;i<N;i++){
            double frac = (N==1? 0.5 : (double)i/(N-1));
            double az = center + (frac-0.5)*2.0*span;
            auto u = unit_from_angle(az);
            Ugt.push_back({u[0],u[1]});
            double a = 0.9 + 0.2*rng.uni(); Agt.push_back(a);
            // синтез одного короткого фрагмента
            vector<double> src = gen_source_signal(S.nsamp, S.fs, rng, S.f0*(0.9+0.2*rng.uni()));
            for(int m=0;m<3;m++){
                array<double,2> r = {geom.pos[m][0], geom.pos[m][1]};
                double tau = - (r[0]*u[0]+r[1]*u[1]) / S.c;
                double ds = tau * S.fs;
                apply_delay_add(sig[m], src, ds, a);
            }
        }
        // шум
        for(int i=0;i<3;i++){
            double p=0; for(double v: sig[i]) p+=v*v; p/=max(1,S.nsamp);
            double snr = pow(10.0, S.snr_db/10.0);
            double nv = (p>0? p/snr : 1.0/snr);
            for(int n=0;n<S.nsamp;n++) sig[i][n] += sqrt(nv)*0.5*rng.norm();
        }
        // фічі та інференс слотів
        auto feat = crossspectra_features(sig, F);
        auto slots = net.forward_slots(feat.x, K);
        if(g_refine_gcc){
        double th_ref = (g_refine_th_s >= 0.0 ? g_refine_th_s : th_s);
        double win_s = max(0.1, g_refine_win_ms) * 1e-3;
        for(int k=0;k<K;k++){
            if(slots[k].s < (float)th_ref) continue;
            array<double,2> u0 = { (double)slots[k].u[0], (double)slots[k].u[1] };
            auto uR = refine_dir_gcc_window(geom, S.c, sig[0], sig[1], sig[2], F.nfft, F.fs, u0, win_s);
            slots[k].u[0] = (float)uR[0]; slots[k].u[1] = (float)uR[1];
        }
    }
        vector<double> az_slots;
        for(int s=0;s<(int)slots.size();++s){
            if(slots[s].s < (float)th_s) continue; // фільтр по впевненості
            az_slots.push_back( atan2((double)slots[s].u[1], (double)slots[s].u[0]) * 180.0/PI );
        }
        // GT у градусах
        vector<double> az_gts; az_gts.reserve(Ugt.size());
        for(auto& u: Ugt) az_gts.push_back( atan2(u[1], u[0]) * 180.0/PI );
        tr.push_back({t, move(az_gts), move(az_slots)});
    }
    return tr;
}

// Спільний будівник кадру: з GT-напрямків Ugt + Agt синтезує сигнали, додає шум, робить фічі,
// запускає мережу й повертає az_slots (у градусах) вище порога th_s.
static inline void build_frame_slots(
    const MLP& net, const MicGeom& geom, const SynthConf& S, const FeatConf& F,
    RNG& rng, const vector<array<double,2>>& Ugt, const vector<double>& Agt,
    int K, double th_s, vector<double>& az_gts_out, vector<double>& az_slots_out)
{
    vector<vector<double>> sig(3, vector<double>(S.nsamp,0.0));
    // синтез усіх джерел у кадрі
    for(size_t i=0;i<Ugt.size();++i){
        auto u = Ugt[i]; double a = (i < Agt.size()? Agt[i] : 1.0);
        vector<double> src = gen_source_signal(S.nsamp, S.fs, rng, S.f0*(0.9+0.2*rng.uni()));
        for(int m=0;m<3;m++){
            array<double,2> r = {geom.pos[m][0], geom.pos[m][1]};
            double tau = - (r[0]*u[0]+r[1]*u[1]) / S.c;
            double ds = tau * S.fs;
            apply_delay_add(sig[m], src, ds, a);
        }
    }
    // шум до потрібного SNR
    for(int i=0;i<3;i++){
        double p=0; for(double v: sig[i]) p+=v*v; p/=max(1,S.nsamp);
        double snr = pow(10.0, S.snr_db/10.0);
        double nv = (p>0? p/snr : 1.0/snr);
        for(int n=0;n<S.nsamp;n++) sig[i][n] += sqrt(nv)*0.5*rng.norm();
    }
    // фічі та слоти
    auto feat = crossspectra_features(sig, F);
    auto slots = net.forward_slots(feat.x, K);
    az_slots_out.clear();
    for(int s=0;s<(int)slots.size();++s){
        if(slots[s].s < (float)th_s) continue;
        az_slots_out.push_back( atan2((double)slots[s].u[1], (double)slots[s].u[0]) * 180.0/PI );
    }
    // GT у градусах
    az_gts_out.clear(); az_gts_out.reserve(Ugt.size());
    for(auto& u: Ugt) az_gts_out.push_back( atan2(u[1], u[0]) * 180.0/PI );
}

// 1) K джерел «конвоєм» летять уздовж станції: одна й та сама траєкторія по прямій,
//    але з рівномірним фазовим зсувом уздовж траси (постійна міжвідстань).
static vector<TracePtMulti> multi_test_convoy(const MLP& net,
                                              const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                                              double dur_s, RNG& rng, int K, double th_s)
{
    int steps = (int)floor(dur_s * (S.fs / F.nfft)); steps = max(20, steps);
    vector<TracePtMulti> tr; tr.reserve(steps);
    double az0 = -120.0*PI/180.0, az1 = +120.0*PI/180.0;
    double sep = 1.0 / max(1,K);              // частка довжини траси між джерелами
    for(int k=0;k<steps;k++){
        double s = (double)k/(steps-1);
        vector<array<double,2>> Ugt; Ugt.reserve(K);
        vector<double> Agt; Agt.reserve(K);
        for(int i=0;i<K;i++){
            double si = s + i*sep; si -= floor(si); // wrap [0,1)
            double az = az0 + (az1-az0)*si;
            auto u = unit_from_angle(az);
            Ugt.push_back({u[0],u[1]});
            Agt.push_back(0.9 + 0.2*rng.uni());
        }
        vector<double> az_gts, az_slots;
        build_frame_slots(net, geom, S, F, rng, Ugt, Agt, K, th_s, az_gts, az_slots);
        tr.push_back({ (double)k/steps*dur_s, move(az_gts), move(az_slots) });
    }
    return tr;
}

// 2) K незалежних джерел: кожне має власний початковий азимут і кутову швидкість (ліворуч/праворуч).
static vector<TracePtMulti> multi_test_independent(const MLP& net,
                                                   const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                                                   double dur_s, RNG& rng, int K, double th_s)
{
    int steps = (int)floor(dur_s * (S.fs / F.nfft)); steps = max(20, steps);
    vector<TracePtMulti> tr; tr.reserve(steps);
    // вибираємо для кожного слоту власні параметри руху
    vector<double> a0(K), w(K); // старт і кутова швидкість (рад/с)
    double w_ref = (240.0*PI/180.0)/dur_s; // "здоровий" темп
    for(int i=0;i<K;i++){
        a0[i] = (rng.uni()*2.0-1.0) * (160.0*PI/180.0);
        w[i]  = (rng.uni()*2.0-1.0) * 1.2 * w_ref;
        if(fabs(w[i]) < 0.25*w_ref) w[i] = copysign(0.25*w_ref, (w[i]==0? 1.0 : w[i]));
    }
    for(int k=0;k<steps;k++){
        double t = (double)k/steps * dur_s;
        vector<array<double,2>> Ugt; Ugt.reserve(K);
        vector<double> Agt; Agt.reserve(K);
        for(int i=0;i<K;i++){
            double az = a0[i] + w[i]*t;
            while(az >  PI) az -= 2.0*PI;
            while(az <= -PI) az += 2.0*PI;
            auto u = unit_from_angle(az);
            Ugt.push_back({u[0],u[1]});
            Agt.push_back(0.9 + 0.2*rng.uni());
        }
        vector<double> az_gts, az_slots;
        build_frame_slots(net, geom, S, F, rng, Ugt, Agt, K, th_s, az_gts, az_slots);
        tr.push_back({ t, move(az_gts), move(az_slots) });
    }
    return tr;
}

// 3) K-1 джерел: як у (2), але одне місце свідомо порожнє — дивимось, чи з’являтимуться фантоми.
static vector<TracePtMulti> multi_test_missing(const MLP& net,
                                               const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                                               double dur_s, RNG& rng, int K, double th_s)
{
    int Kreal = max(0, K-1);
    int steps = (int)floor(dur_s * (S.fs / F.nfft)); steps = max(20, steps);
    vector<TracePtMulti> tr; tr.reserve(steps);
    vector<double> a0(Kreal), w(Kreal);
    double w_ref = (240.0*PI/180.0)/dur_s;
    for(int i=0;i<Kreal;i++){
        a0[i] = (rng.uni()*2.0-1.0) * (160.0*PI/180.0);
        w[i]  = (rng.uni()*2.0-1.0) * 1.1 * w_ref;
        if(fabs(w[i]) < 0.2*w_ref) w[i] = copysign(0.2*w_ref, (w[i]==0? 1.0 : w[i]));
    }
    for(int k=0;k<steps;k++){
        double t = (double)k/steps * dur_s;
        vector<array<double,2>> Ugt; Ugt.reserve(Kreal);
        vector<double> Agt; Agt.reserve(Kreal);
        for(int i=0;i<Kreal;i++){
            double az = a0[i] + w[i]*t;
            while(az >  PI) az -= 2.0*PI;
            while(az <= -PI) az += 2.0*PI;
            auto u = unit_from_angle(az);
            Ugt.push_back({u[0],u[1]});
            Agt.push_back(0.9 + 0.2*rng.uni());
        }
        vector<double> az_gts, az_slots;
        build_frame_slots(net, geom, S, F, rng, Ugt, Agt, K, th_s, az_gts, az_slots);
        tr.push_back({ t, move(az_gts), move(az_slots) });
    }
    return tr;
}

// ====== CROSSING-TEST: 2 GT назустріч із перехрестям азимутів ======
// Генерує трек перехрещення: az1: -90→+90, az2: +90→-90 (зустріч у 0°)
static vector<TracePtMulti> multi_test_crossing(const MLP& net,
                                                const MicGeom& geom, const SynthConf& S, const FeatConf& F,
                                                double dur_s, RNG& rng, int K, double th_s)
{
    const int steps = 400;
    vector<TracePtMulti> tr; tr.reserve(steps);
    for(int k=0;k<steps;++k){
        double t = (double)k/(steps-1);
        double az1 = -90.0 + 180.0*t;   // deg
        double az2 = +90.0 - 180.0*t;   // deg
        auto u1 = unit_from_angle(az1 * PI/180.0);
        auto u2 = unit_from_angle(az2 * PI/180.0);
        vector<array<double,2>> Ugt = { {u1[0],u1[1]}, {u2[0],u2[1]} };
        vector<double> Agt = {1.0, 1.0};
        vector<double> az_gts, az_slots;
        build_frame_slots(net, geom, S, F, rng, Ugt, Agt, K, th_s, az_gts, az_slots);
        tr.push_back({ t*dur_s, std::move(az_gts), std::move(az_slots) });
    }
    return tr;
}

static void save_svg_multi(const string& path, const vector<TracePtMulti>& T, int K=0, double th_s=0.0){
    if(T.empty()) return;
    double t0=T.front().t, t1=T.back().t;
    double amin=-180, amax=180;
    int W=1100, H=420, pad=50;
    auto mapx=[&](double t){ return pad + (int)((t - t0)/(t1-t0) * (W-2*pad)); };
    auto mapy=[&](double a){ return H-pad - (int)((a-amin)/(amax-amin)*(H-2*pad)); };
    // будує path, розриваючи по mask[i]==0 і на wrap-стрибках (>180°)
    //auto path_from_series_mask = [&](const vector<double>& series, const vector<uint8_t>& mask)->string{
    // будує path; у цій версії маску (видимість) не використовуємо — вся серія валідна
    auto path_from_series_mask = [&](const vector<double>& series)->string{
        string s; bool has=false; double prevA=0.0; bool prevValid=false;
        for(size_t i=0;i<series.size();++i){
            //bool valid = (i<mask.size() ? mask[i]!=0 : true);
            bool valid = true;
            int x = mapx(T[i].t);
            if(valid){
                double a = series[i];
                int y = mapy(a);
                bool wrapBreak=false;
                if(prevValid){
                    double da = fabs(a - prevA);
                    if(da > 180.0) wrapBreak = true;
                }
                if(!has || wrapBreak || !prevValid){ s += (has? " M " : "M "); s += to_string(x); s+=' '; s+=to_string(y); has=true; }
                else { s += " L "; s += to_string(x); s+=' '; s+=to_string(y); }
                prevA = a; prevValid = true;
            }else{
                prevValid=false;
            }
        }
        return s;
    };
    vector<string> slotColors = {"blue","purple","orange","green","red","brown","teal","magenta"};
    // Обчислюємо фактичну максимальну кількість GT у будь-який момент
    int max_gts = 0;
    for (auto& P: T) max_gts = std::max<int>(max_gts, (int)P.az_gts.size());
    if (K <= 0) {
        // якщо не передали K — оцінімо за довжиною az_slots кадру
        for (auto& P: T) { K = (int)max(K, (int)P.az_slots.size()); }
        if (K<=0) K= (int)slotColors.size();
    }
    int max_slots = std::min((int)slotColors.size(), K);
 
    ofstream f(path);
    f<<"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    f<<"<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f<<"<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
    f<<"<line x1='"<<pad<<"' y1='"<<H-pad<<"' x2='"<<(W-pad)<<"' y2='"<<H-pad<<"' stroke='black'/>\n";
    f<<"<line x1='"<<pad<<"' y1='"<<pad<<"' x2='"<<pad<<"' y2='"<<(H-pad)<<"' stroke='black'/>\n";
    {
      std::ostringstream title;
      title<<"Azimuth vs time (deg): GT &amp; slots (K="<<K<<", th_s="<<th_s<<")";
      f<<"<text x='"<<(W/2)<<"' y='20' font-size='14' text-anchor='middle'>"<<title.str()<<"</text>\n";
    }
    // GT: збираємо серію та маску присутності; будуємо path з розривами
    for(int g=0; g<max_gts; ++g){
        vector<double> series; series.reserve(T.size());
        vector<uint8_t> mask;  mask.reserve(T.size());
        for(size_t i=0;i<T.size();++i){
            if(g < (int)T[i].az_gts.size()){ series.push_back(T[i].az_gts[g]); mask.push_back(1); }
            else { series.push_back(0.0); mask.push_back(0); }
        }
        string p = path_from_series_mask(series/*, mask*/);
        if(!p.empty()){
            int gray = std::min(180, 30 + g*25);
            f<<"<path d='"<<p<<"' fill='none' stroke='rgb("<<gray<<","<<gray<<","<<gray<<")' stroke-width='2'/>\n";
        }
    }
    // Слоти: серії фіксованої довжини K (az_slots уже K-розмірні), маски беремо з slot_on
    for(int s=0; s<max_slots; ++s){
        vector<double> series; series.reserve(T.size());
        vector<uint8_t> mask;  mask.reserve(T.size());
        for(size_t i=0;i<T.size();++i){
            if(s < (int)T[i].az_slots.size()){ series.push_back(T[i].az_slots[s]); }
            else { series.push_back(0.0); }
            //mask.push_back( (s < (int)T[i].slot_on.size()) ? T[i].slot_on[s] : 0 );
        }
        string p = path_from_series_mask(series/*, mask*/);
        if(!p.empty()){
            string col = slotColors[s % (int)slotColors.size()];
            f<<"<path d='"<<p<<"' fill='none' stroke='"<<col<<"' stroke-width='1.8' stroke-dasharray='5,3'/>\n";
        }
    }
    // легенда
    int lx = W - pad - 240, ly = pad + 15, dy = 17;
    {
      std::ostringstream gtcap; gtcap<<"GT (до "<<max_gts<<" ліній, сірі)";
      f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12'>"<<gtcap.str()<<"</text>\n"; ly+=dy;
    }
    for(int s=0;s<max_slots;++s){
        f<<"<text x='"<<lx<<"' y='"<<ly<<"' font-size='12' fill='"<<slotColors[s]<<"'>slot "<<s<<" (s≥th)</text>\n"; ly+=dy;
    }
    f<<"</svg>\n";
}

// Спрощене перевантаження — забираємо, щоб не було неоднозначності
static void save_svg_multi(const string& path, const vector<TracePtMulti>& T){
    // делегуємо на повну версію з дефолтами
    save_svg_multi(path, T, 0, 0.0);
}

// === Агрегатор скалярних рядів для двопанельного графіка =====================
// Беремо GT з індексом gt_idx (зазвичай 0), а як MLP — на кожному кроці
// обираємо слот із мінімальною кутовою різницею до цього GT.

static void build_series_from_trace(
    const std::vector<TracePtMulti>& T,
    int gt_idx,
    std::vector<double>& t,
    std::vector<double>& az_gt,
    std::vector<double>& az_mlp_best)
{
    t.clear(); az_gt.clear(); az_mlp_best.clear();
    t.reserve(T.size()); az_gt.reserve(T.size()); az_mlp_best.reserve(T.size());
    double last_mlp = 0.0; bool have_last=false;
    for(const auto& P : T){
        if(gt_idx >= (int)P.az_gts.size()) continue; // немає такого GT у цій точці
        double gt = P.az_gts[gt_idx];
        // знайти найближчий слот до gt
        double best = gt; // за замовч., якщо слотів нема — покажемо GT (щоб не було NaN/дір)
        double best_err = 1e9;
        for(size_t s=0; s<P.az_slots.size(); ++s){
            double cand = P.az_slots[s];
            double e = ang_diff_deg(cand, gt);
            if(e < best_err){ best_err=e; best=cand; }
        }
        // якщо слотів немає зовсім — можемо тягнути попереднє значення, аби лінія не стрибала
        if(P.az_slots.empty() && have_last) best = last_mlp;
        t.push_back(P.t);
        az_gt.push_back(gt);
        az_mlp_best.push_back(best);
        last_mlp = best; have_last = true;
    }
}

// ===== УТИЛІТА РЕНДЕРА ДВОПАНЕЛЬНОГО SVG =====
static void render_azimuth_with_errors_svg(
    const string& out_svg,
    const string& title,
    const vector<double>& t,             // time axis (s) або порожній => індекси
    const vector<double>& az_gt_deg,     // GT
    const vector<double>& az_mlp_deg,    // MLP
    const vector<double>* az_gcc_deg,    // GCC (опційно)
    const vector<double>* az_ctm_deg     // CTM (опційно)
){
    auto N = (int)az_gt_deg.size();
    auto Ylim = [&](const vector<double>& v){
        double mn= 1e9, mx=-1e9;
        for(double x: v){ mn=min(mn,x); mx=max(mx,x); }
        return pair<double,double>{mn,mx};
    };
    auto [mn_gt, mx_gt]   = Ylim(az_gt_deg);
    auto [mn_mlp, mx_mlp] = Ylim(az_mlp_deg);
    double mn = min(mn_gt, mn_mlp);
    double mx = max(mx_gt, mx_mlp);
    if(az_gcc_deg){ auto [mng,mxg]=Ylim(*az_gcc_deg); mn=min(mn,mng); mx=max(mx,mxg); }
    if(az_ctm_deg){ auto [mnc,mxc]=Ylim(*az_ctm_deg); mn=min(mn,mnc); mx=max(mx,mxc); }
    if(mx-mn < 1e-3){ mn-=1; mx+=1; }

    // Помилки (|Δaz| з урахуванням періодичності)
    auto ang_diff = [](double a, double b){
        double d=fmod(a-b+540.0,360.0)-180.0; return fabs(d);
    };
    vector<double> e_mlp(N), e_gcc;
    for(int i=0;i<N;i++) e_mlp[i]=ang_diff(az_mlp_deg[i], az_gt_deg[i]);
    if(az_gcc_deg){
        e_gcc.resize(N);
        for(int i=0;i<N;i++) e_gcc[i]=ang_diff((*az_gcc_deg)[i], az_gt_deg[i]);
    }
    double emax = 0.0; for(double v: e_mlp) emax=max(emax,v);
    for(double v: e_gcc) emax=max(emax,v);
    if(emax < 1e-6) emax = 1.0;

    // Розміри
    const int W=960, H=560;
    const int L=60, R=20, T=40, B=50;
    const int GAP=30;               // відступ між панелями
    const int Htop=260, Hbot=160;   // висоти панелей
    const int AxTopY0=T, AxTopY1=T+Htop;
    const int AxBotY0=AxTopY1+GAP, AxBotY1=AxBotY0+Hbot;
    double plotW = W - L - R;

    auto X = [&](int i){ return L + plotW * (N>1 ? (double)i/(N-1) : 0.0); };
    auto Xc = [&](double tt){
        // якщо t задано в секундах — масштабуй по мін/макс
        double t0 = t.empty()? 0.0 : t.front();
        double t1 = t.empty()? (double)(N>1?N-1:1) : t.back();
        double den = (t1>t0? (t1-t0) : 1.0);
        return L + plotW * ((tt - t0)/den);
    };
    auto Ytop = [&](double az){ return AxTopY1 - (az - mn) / (mx - mn) * (Htop-10); };
    auto Ybot = [&](double e ){ return AxBotY1 - (e  / emax) * (Hbot-10); };

    ofstream svg(out_svg);
    svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
        <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
    svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
    svg << "<text x='"<<L<<"' y='20' font-size='16'>"<<title<<"</text>\n";

    // --- Верхня панель: азимути ---
    svg << "<line x1='"<<L<<"' y1='"<<AxTopY1<<"' x2='"<<(W-R)<<"' y2='"<<AxTopY1<<"' stroke='black'/>\n";
    svg << "<line x1='"<<L<<"' y1='"<<AxTopY0<<"' x2='"<<L<<"' y2='"<<AxTopY1<<"' stroke='black'/>\n";
    svg << "<text x='"<<(W/2-50)<<"' y='"<<(AxTopY1+20)<<"' font-size='12'>"<<(t.empty()?"Frame index":"Time, s")<<"</text>\n";
    svg << "<text x='-"<<(T+Htop/2)<<"' y='16' transform='rotate(-90)' font-size='12'>Azimuth, deg</text>\n";

    auto poly = [&](const vector<double>& v, const string& color){
        svg << "<polyline fill='none' stroke='"<<color<<"' stroke-width='1' points='";
        if(t.empty()){
            for(int i=0;i<N;i++) svg << X(i) << "," << Ytop(v[i]) << " ";
        }else{
            for(int i=0;i<N;i++) svg << Xc(t[i]) << "," << Ytop(v[i]) << " ";
        }
        svg << "'/>\n";
    };
    // GT / MLP / GCC / CTM (малюємо тільки ті, що передані)
    poly(az_gt_deg,  "black");
    poly(az_mlp_deg, "red");
    if(az_gcc_deg)  poly(*az_gcc_deg, "blue");
    if(az_ctm_deg)  poly(*az_ctm_deg, "green");

    // Легенда верхньої панелі
    int lx=W-R-210, ly=AxTopY0+10;
    int linesTop = 2 + (az_gcc_deg?1:0) + (az_ctm_deg?1:0);
    int boxTopH  = 8 + linesTop*18;
    svg << "<rect x='"<<lx<<"' y='"<<ly<<"' width='200' height='"<<boxTopH<<"' fill='white' stroke='gray'/>\n";
    auto legTop = [&](int dy, const char* color, const char* name){
        svg << "<line x1='"<<(lx+10)<<"' y1='"<<(ly+14+dy)<<"' x2='"<<(lx+50)<<"' y2='"<<(ly+14+dy)<<"' stroke='"<<color<<"'/>\n";
        svg << "<text x='"<<(lx+60)<<"' y='"<<(ly+18+dy)<<"' font-size='12'>"<<name<<"</text>\n";
    };
    legTop(0,   "black", "GT");
    legTop(18,  "red",   "MLP");
    int nextDY = 36;
    if(az_gcc_deg){ legTop(nextDY, "blue", "GCC-PHAT"); nextDY+=18; }
    if(az_ctm_deg){ legTop(nextDY, "green","CTM"); }

    // --- Нижня панель: помилки ---
    svg << "<line x1='"<<L<<"' y1='"<<AxBotY1<<"' x2='"<<(W-R)<<"' y2='"<<AxBotY1<<"' stroke='black'/>\n";
    svg << "<line x1='"<<L<<"' y1='"<<AxBotY0<<"' x2='"<<L<<"' y2='"<<AxBotY1<<"' stroke='black'/>\n";
    svg << "<text x='"<<(W/2-50)<<"' y='"<<(AxBotY1+20)<<"' font-size='12'>"<<(t.empty()?"Frame index":"Time, s")<<"</text>\n";
    svg << "<text x='-"<<(AxBotY0+Hbot/2)<<"' y='16' transform='rotate(-90)' font-size='12'>|Δaz|, deg</text>\n";

    auto poly_err = [&](const vector<double>& v, const string& color){
        svg << "<polyline fill='none' stroke='"<<color<<"' stroke-width='1' points='";
        if(t.empty()){
            for(int i=0;i<N;i++) svg << X(i) << "," << Ybot(v[i]) << " ";
        }else{
            for(int i=0;i<N;i++) svg << Xc(t[i]) << "," << Ybot(v[i]) << " ";
        }
        svg << "'/>\n";
    };
    poly_err(e_mlp, "red");
    if(az_gcc_deg) poly_err(e_gcc, "blue");

    // Легенда нижньої панелі
    int l2x=W-R-210, l2y=AxBotY0+10;
    int linesBot = 1 + (az_gcc_deg?1:0);
    int boxBotH  = 8 + linesBot*18;
    svg << "<rect x='"<<l2x<<"' y='"<<l2y<<"' width='200' height='"<<boxBotH<<"' fill='white' stroke='gray'/>\n";
    auto legBot = [&](int dy, const char* color, const char* name){
        svg << "<line x1='"<<(l2x+10)<<"' y1='"<<(l2y+14+dy)<<"' x2='"<<(l2x+50)<<"' y2='"<<(l2y+14+dy)<<"' stroke='"<<color<<"'/>\n";
        svg << "<text x='"<<(l2x+60)<<"' y='"<<(l2y+18+dy)<<"' font-size='12'>"<<name<<"</text>\n";
    };
    legBot(0, "red",  "MLP |Δaz|");
    if(az_gcc_deg) legBot(18, "blue", "GCC |Δaz|");

    svg << "</svg>\n";
}

// Структура для збереження результатів одного експерименту
// (для GCC у mae_deg кладемо MAE саме GCC, для MLP/PINN – multihead MAE)
struct ExpResult {
    string name;
    int repeat = 0;
    int nsrc;
    double snr_db = 0.0;
    double train_snr_db = 0.0, val_snr_db = 0.0; // for distribution-shift audit
    int    multihead = 0;         // 0=GCC, 1=MLP/PINN (multi-head режим у цій програмі)
    string phys_mode;             // "off/geom/phase/both" (як у phys_mode_to_cstr)
    double w_phys = 0.0;
    double w_phase = 0.0;
    double w_att  = 0.0;
    int    additional_inputs = 0; // 0/1
    double mae_deg = 0.0;
    double medae_deg = 0.0;
    int tp = 0, fp = 0, fn = 0;
    double amp_mae = 0.0;

    // Runtime accounting. All times are seconds unless stated otherwise.
    double gen_train_time = 0.0;     // synthetic training-set generation
    double gen_val_time   = 0.0;     // synthetic validation/test-set generation
    double train_time = 0.0;         // model fitting only; 0 for non-trainable baselines
    double val_time   = 0.0;         // inference + metric computation only; excludes generation
    int    train_samples = 0;
    int    val_samples   = 0;
    double inference_ms_per_sample = 0.0;
    double validation_samples_per_sec = 0.0;
    double train_ms_per_sample_epoch = 0.0;

    // Slot stability on temporal sequences (тільки для multi-head):
    double seq_mae_deg = 0.0;        // MAE на послідовності (після Hungarian-асайнмента)
    double slot_switch_rate = 0.0;   // частка зміни слоту між сусідніми кадрами
    double slot_stability = 0.0;     // 1 - slot_switch_rate

    // Correct FN-penalized MAE (from thresholded TP at the primary tol); not GOSPA.
    double pmae_tp = 0.0;
    // Multi-threshold detection metrics: [0]=5deg [1]=10deg [2]=30deg.
    int    tp5=0,fp5=0,fn5=0, tp10=0,fp10=0,fn10=0, tp30=0,fp30=0,fn30=0;
    double mae_tp5=0.0, mae_tp10=0.0, mae_tp30=0.0; // matched-TP mean angle per tol
    // Correctly aggregated per-run means/stds (filled by quick summary): mean of
    // per-run F1/pMAE, NOT F1 computed from averaged rounded counts.
    double f1_5_avg=0,f1_5_sd=0,f1_10_avg=0,f1_10_sd=0,f1_30_avg=0,f1_30_sd=0;
    double pmae5_avg=0,pmae5_sd=0,pmae10_avg=0,pmae10_sd=0,pmae30_avg=0,pmae30_sd=0;
    double pmae_tp_avg=0,pmae_tp_sd=0;
    // Un-rounded count mean/std for the quick summary (the int tp/fp/fn round).
    double tp_avg=0,tp_sd=0,fp_avg=0,fp_sd=0,fn_avg=0,fn_sd=0;
};

// ---------- Допоміжні структури для стрес-тестів ----------
struct StressNoisePoint {
    double snr_db;   // SNR тестового датасету (val)
    double mae_deg;  // MAE multi-head моделі в градусах
};

struct StressDomainPoint {
    std::string name; // назва сценарію (clean→clean, clean→noisy, clean→geo+10%)
    double      mae_deg;
};

// дуже простий SVG-графік: по осі X – індекс експерименту, по осі Y – mae
static void svg_plot_mae(const std::vector<ExpResult>& R, const std::string& path="autoexp_mae.svg")
{
    if (R.empty()) return;
    const int W = 800;
    const int H = 300;
    double maxy = 0.0;
    for (auto& r : R) maxy = std::max(maxy, r.mae_deg);
    if (maxy <= 0) maxy = 1.0;
    std::ofstream f(path);
    f << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f << "<rect width='100%' height='100%' fill='white'/>\n";
    int n = (int)R.size();
    for (int i=0;i<n;i++){
        double x = 40 + (double)(W-80) * i / std::max(1,n-1);
        double y = H - 30 - (double)(H-60) * (R[i].mae_deg / maxy);
        f << "<circle cx='"<<x<<"' cy='"<<y<<"' r='4' fill='blue'/>\n";
        f << "<text x='"<<x-10<<"' y='"<<H-10<<"' font-size='10'>"<<(i+1)<<"</text>\n";
    }
    f << "<text x='10' y='15' font-size='12'>MAE, deg</text>\n";
    f << "</svg>\n";
}

// простий SVG для часу train/val
static void svg_plot_time(const std::vector<ExpResult>& R, const std::string& path="autoexp_time.svg")
{
    if (R.empty()) return;
    const int W = 800;
    const int H = 300;
    double maxy = 0.0;
    for (auto& r : R){
        maxy = std::max(maxy, r.train_time);
        maxy = std::max(maxy, r.val_time);
    }
    if (maxy <= 0) maxy = 1.0;
    std::ofstream f(path);
    f << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f << "<rect width='100%' height='100%' fill='white'/>\n";
    int n = (int)R.size();
    for (int i=0;i<n;i++){
        double x = 40 + (double)(W-80) * i / std::max(1,n-1);
        // train – синій, val – червоний
        double y1 = H - 30 - (double)(H-60) * (R[i].train_time / maxy);
        double y2 = H - 30 - (double)(H-60) * (R[i].val_time   / maxy);
        f << "<circle cx='"<<x<<"' cy='"<<y1<<"' r='4' fill='blue'/>\n";
        f << "<circle cx='"<<x<<"' cy='"<<y2<<"' r='4' fill='red'/>\n";
    }
    f << "<text x='10' y='15' font-size='12'>time, s (blue=train, red=val)</text>\n";
    f << "</svg>\n";
}

// --- SVG: noise sweep (MAE vs SNR) для однієї моделі ---
void svg_plot_stress_noise(const vector<StressNoisePoint>& pts, const string& fname){
    if(pts.empty()) return;
    double minS = pts.front().snr_db, maxS = pts.front().snr_db;
    double minM = pts.front().mae_deg, maxM = pts.front().mae_deg;
    for(const auto& p: pts){
        minS = min(minS, p.snr_db);
        maxS = max(maxS, p.snr_db);
        minM = min(minM, p.mae_deg);
        maxM = max(maxM, p.mae_deg);
    }
    if(fabs(maxS-minS)<1e-6){ minS-=1; maxS+=1; }
    if(fabs(maxM-minM)<1e-6){ minM-=1; maxM+=1; }

    int W=800, H=500;
    int L=80, R=20, T=30, B=60;

    auto sx = [&](double snr){
        return L + (int)std::round((snr-minS)/(maxS-minS) * (W-L-R));
    };
    auto sy = [&](double mae){
        return T + (int)std::round((maxM-mae)/(maxM-minM) * (H-T-B));
    };

    ofstream f(fname);
    if(!f.is_open()){
        cerr<<"[SVG] can't open "<<fname<<"\n";
        return;
    }
    f << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\""<<W<<"\" height=\""<<H<<"\">\n";
    f << "<rect x=\"0\" y=\"0\" width=\""<<W<<"\" height=\""<<H<<"\" fill=\"white\" />\n";

    // Axes
    int x0=L, x1=W-R, y0=H-B, y1=T;
    f << "<line x1=\""<<x0<<"\" y1=\""<<y0<<"\" x2=\""<<x1<<"\" y2=\""<<y0<<"\" stroke=\"black\" stroke-width=\"2\" />\n";
    f << "<line x1=\""<<x0<<"\" y1=\""<<y0<<"\" x2=\""<<x0<<"\" y2=\""<<y1<<"\" stroke=\"black\" stroke-width=\"2\" />\n";

    // Ticks on SNR axis
    int nticks = (int)pts.size();
    for(const auto& p: pts){
        int x = sx(p.snr_db);
        f << "<line x1=\""<<x<<"\" y1=\""<<y0<<"\" x2=\""<<x<<"\" y2=\""<<(y0+5)<<"\" stroke=\"black\" />\n";
        f << "<text x=\""<<x<<"\" y=\""<<(y0+20)<<"\" font-size=\"14\" text-anchor=\"middle\">"
          << (int)std::round(p.snr_db) << "</text>\n";
    }

    // Ticks on MAE axis (4 шт.)
    for(int i=0;i<=4;i++){
        double frac = (double)i/4.0;
        double mae = minM + frac*(maxM-minM);
        int y = sy(mae);
        f << "<line x1=\""<<(x0-5)<<"\" y1=\""<<y<<"\" x2=\""<<x0<<"\" y2=\""<<y<<"\" stroke=\"black\" />\n";
        f << "<text x=\""<<(x0-8)<<"\" y=\""<<(y+4)<<"\" font-size=\"12\" text-anchor=\"end\">"
          << fmt(mae,1) << "</text>\n";
    }

    // Axis labels
    f << "<text x=\""<<(x0 + (x1-x0)/2)<<"\" y=\""<<(H-10)<<"\" font-size=\"16\" text-anchor=\"middle\">SNR, dB</text>\n";
    f << "<text x=\""<<20<<"\" y=\""<<(y1+10)<<"\" font-size=\"16\" transform=\"rotate(-90 20 "<<(y1+10)<<")\">MAE, deg</text>\n";
    f << "<text x=\""<<(W/2)<<"\" y=\""<<(T-8)<<"\" font-size=\"18\" text-anchor=\"middle\">Noise sweep: MAE vs SNR</text>\n";

    // Polyline
    f << "<polyline fill=\"none\" stroke=\"blue\" stroke-width=\"2\" points=\"";
    for(size_t i=0;i<pts.size();++i){
        if(i) f<<" ";
        f<<sx(pts[i].snr_db)<<","<<sy(pts[i].mae_deg);
    }
    f << "\" />\n";

    // Points
    for(const auto& p: pts){
        int x = sx(p.snr_db);
        int y = sy(p.mae_deg);
        f << "<circle cx=\""<<x<<"\" cy=\""<<y<<"\" r=\"3\" fill=\"red\" />\n";
    }

    f << "</svg>\n";
    cerr<<"[SVG] written "<<fname<<"\n";
}

// --- SVG: domain shift (категоріальні сценарії) ---
void svg_plot_stress_domain(const vector<StressDomainPoint>& pts, const string& fname){
    if(pts.empty()) return;
    double minM = pts.front().mae_deg, maxM = pts.front().mae_deg;
    for(const auto& p: pts){
        minM = min(minM, p.mae_deg);
        maxM = max(maxM, p.mae_deg);
    }
    if(fabs(maxM-minM)<1e-6){ minM-=1; maxM+=1; }

    int W=700, H=450;
    int L=120, R=20, T=40, B=80;

    auto sx = [&](int idx){
        int n = (int)pts.size();
        if(n<=1) return L + (W-L-R)/2;
        double frac = (double)idx/(double)(n-1);
        return L + (int)std::round(frac*(W-L-R));
    };
    auto sy = [&](double mae){
        return T + (int)std::round((maxM-mae)/(maxM-minM) * (H-T-B));
    };

    ofstream f(fname);
    if(!f.is_open()){
        cerr<<"[SVG] can't open "<<fname<<"\n";
        return;
    }
    f << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\""<<W<<"\" height=\""<<H<<"\">\n";
    f << "<rect x=\"0\" y=\"0\" width=\""<<W<<"\" height=\""<<H<<"\" fill=\"white\" />\n";

    int x0=L, x1=W-R, y0=H-B, y1=T;
    f << "<line x1=\""<<x0<<"\" y1=\""<<y0<<"\" x2=\""<<x1<<"\" y2=\""<<y0<<"\" stroke=\"black\" stroke-width=\"2\" />\n";
    f << "<line x1=\""<<x0<<"\" y1=\""<<y0<<"\" x2=\""<<x0<<"\" y2=\""<<y1<<"\" stroke=\"black\" stroke-width=\"2\" />\n";

    // MAE ticks
    for(int i=0;i<=4;i++){
        double frac = (double)i/4.0;
        double mae = minM + frac*(maxM-minM);
        int y = sy(mae);
        f << "<line x1=\""<<(x0-5)<<"\" y1=\""<<y<<"\" x2=\""<<x0<<"\" y2=\""<<y<<"\" stroke=\"black\" />\n";
        f << "<text x=\""<<(x0-8)<<"\" y=\""<<(y+4)<<"\" font-size=\"12\" text-anchor=\"end\">"
          << fmt(mae,1) << "</text>\n";
    }

    // Scenario ticks
    for(size_t i=0;i<pts.size();++i){
        int x = sx((int)i);
        f << "<line x1=\""<<x<<"\" y1=\""<<y0<<"\" x2=\""<<x<<"\" y2=\""<<(y0+5)<<"\" stroke=\"black\" />\n";
        f << "<text x=\""<<x<<"\" y=\""<<(y0+22)<<"\" font-size=\"13\" text-anchor=\"middle\">"
          << pts[i].name << "</text>\n";
    }

    f << "<text x=\""<<(x0 + (x1-x0)/2)<<"\" y=\""<<(H-10)<<"\" font-size=\"16\" text-anchor=\"middle\">scenario</text>\n";
    f << "<text x=\""<<40<<"\" y=\""<<(y1+10)<<"\" font-size=\"16\" transform=\"rotate(-90 40 "<<(y1+10)<<")\">MAE, deg</text>\n";
    f << "<text x=\""<<(W/2)<<"\" y=\""<<(T-12)<<"\" font-size=\"18\" text-anchor=\"middle\">Domain shift: MAE by scenario</text>\n";

    f << "<polyline fill=\"none\" stroke=\"green\" stroke-width=\"2\" points=\"";
    for(size_t i=0;i<pts.size();++i){
        if(i) f<<" ";
        f<<sx((int)i)<<","<<sy(pts[i].mae_deg);
    }
    f << "\" />\n";

    for(size_t i=0;i<pts.size();++i){
        int x = sx((int)i);
        int y = sy(pts[i].mae_deg);
        f << "<circle cx=\""<<x<<"\" cy=\""<<y<<"\" r=\"3\" fill=\"red\" />\n";
    }

    f << "</svg>\n";
    cerr<<"[SVG] written "<<fname<<"\n";
}

// Групований графік: MAE для GCC / MLP / PINN при 1 та 3 джерелах
// Результат: autoexp_mae_grouped.svg
static void svg_plot_mae_grouped(const std::vector<ExpResult>& R,
                                 const std::string& path="autoexp_mae_grouped.svg")
{
    if (R.empty()) return;

    // Індекс 0 = GCC, 1 = MLP, 2 = PINN
    double mae1[3]  = {NAN, NAN, NAN};
    double maem[3]  = {NAN, NAN, NAN};

    auto method_idx = [](const std::string& name)->int{
        if(name.find("gcc_baseline") == 0) return 0;
        if(name.find("mlp_") == 0)         return 1;
        if(name.find("pinn_") == 0)        return 2;
        return -1;
    };

    double maxy = 0.0;
    for(const auto& r : R){
        int mid = method_idx(r.name);
        if(mid < 0) continue;
        if(r.nsrc == 1){
            mae1[mid] = r.mae_deg;
        }else if(r.nsrc > 1){
            maem[mid] = r.mae_deg;
        }
    }

    for(int i=0;i<3;i++){
        if(std::isfinite(mae1[i]))  maxy = std::max(maxy, mae1[i]);
        if(std::isfinite(maem[i]))  maxy = std::max(maxy, maem[i]);
    }
    if(maxy <= 0.0) return;

    const int W = 800;
    const int H = 350;
    const int L = 70, Rm = 20, T = 30, B = 60;
    const int AxH = H - T - B;
    const int AxW = W - L - Rm;

    std::ofstream f(path);
    if(!f.is_open()) return;
    f << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f << "<rect width='100%' height='100%' fill='white'/>\n";

    // Осі
    f << "<line x1='"<<L<<"' y1='"<<(T+AxH)<<"' x2='"<<(L+AxW)<<"' y2='"<<(T+AxH)<<"' stroke='black'/>\n";
    f << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(T+AxH)<<"' stroke='black'/>\n";
    f << "<text x='"<<(W/2-60)<<"' y='"<<(H-10)<<"' font-size='12'>Number of sources (1 vs 3)</text>\n";
    f << "<text x='10' y='"<<(T+AxH/2)<<"' transform='rotate(-90 10,"<<(T+AxH/2)<<")' font-size='12'>MAE, deg</text>\n";

    auto Y = [&](double v)->double{
        if(v<0) v=0;
        if(v>maxy) v=maxy;
        return T + AxH - (v/maxy)*AxH;
    };

    double gx1 = L + AxW*0.25;
    double gx3 = L + AxW*0.75;
    double barW = 20;
    double dx   = barW + 5;

    auto draw_bar = [&](double cx, double val, const char* color){
        if(!std::isfinite(val)) return;
        double x0 = cx - barW*0.5;
        double y0 = Y(val);
        double y1 = T + AxH;
        f << "<rect x='"<<x0<<"' y='"<<y0<<"' width='"<<barW<<"' height='"<<(y1-y0)
          <<"' fill='"<<color<<"' fill-opacity='0.7' stroke='black'/>\n";
    };

    // 1 джерело
    draw_bar(gx1 - dx, mae1[0], "gray");      // GCC
    draw_bar(gx1,      mae1[1], "steelblue"); // MLP
    draw_bar(gx1 + dx, mae1[2], "red");       // PINN

    // 3 джерела
    draw_bar(gx3 - dx, maem[0], "gray");
    draw_bar(gx3,      maem[1], "steelblue");
    draw_bar(gx3 + dx, maem[2], "red");

    // Підписи під групами
    f << "<text x='"<<(gx1-10)<<"' y='"<<(T+AxH+20)<<"' font-size='12'>ns=1</text>\n";
    f << "<text x='"<<(gx3-10)<<"' y='"<<(T+AxH+20)<<"' font-size='12'>ns=3</text>\n";

    // Легенда
    int lx = L + 10;
    int ly = T + 10;
    f << "<rect x='"<<lx<<"' y='"<<ly<<"' width='200' height='60' fill='white' stroke='black'/>\n";
    auto leg = [&](int dy, const char* color, const char* name){
        f << "<rect x='"<<(lx+10)<<"' y='"<<(ly+10+dy-8)<<"' width='15' height='15' fill='"<<color<<"' stroke='black'/>\n";
        f << "<text x='"<<(lx+30)<<"' y='"<<(ly+10+dy+4)<<"' font-size='12'>"<<name<<"</text>\n";
    };
    leg(0,  "gray",      "GCC baseline");
    leg(20, "steelblue", "MLP");
    leg(40, "red",       "MLP + PINN");

    f << "</svg>\n";
}

// Допоміжна функція для оцінки медіани по вектору
static double median(vector<double> v){
    if(v.empty()) return 0.0;
    sort(v.begin(), v.end());
    size_t m = v.size()/2;
    return (v.size()%2) ? v[m] : 0.5*(v[m-1]+v[m]);
}

// Простий sweep-графік MAE від w_phys для ns=1 та ns=multi
// Використовуємо вектор пар (w_phys, MAE)
static void svg_plot_wphys(const std::vector<std::pair<double,double>>& sweep1,
                           const std::vector<std::pair<double,double>>& sweepM,
                           const std::string& path="autoexp_wphys.svg")
{
    if(sweep1.empty() && sweepM.empty()) return;

    double minx = 1e9, maxx = -1e9;
    double maxy = 0.0;
    auto upd = [&](const std::vector<std::pair<double,double>>& v){
        for(auto& p : v){
            minx = std::min(minx, p.first);
            maxx = std::max(maxx, p.first);
            maxy = std::max(maxy, p.second);
        }
    };
    upd(sweep1);
    upd(sweepM);
    if(maxy <= 0.0) return;
    if(!std::isfinite(minx) || !std::isfinite(maxx) || minx==maxx){
        minx = 0.0;
        maxx = std::max(1.0, maxx);
    }

    const int W = 800;
    const int H = 350;
    const int L = 70, Rm = 20, T = 30, B = 60;
    const int AxH = H - T - B;
    const int AxW = W - L - Rm;

    auto X = [&](double x)->double{
        return L + (x - minx) / (maxx - minx) * AxW;
    };
    auto Y = [&](double v)->double{
        if(v<0) v=0;
        if(v>maxy) v=maxy;
        return T + AxH - (v/maxy)*AxH;
    };

    std::ofstream f(path);
    if(!f.is_open()) return;
    f << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f << "<rect width='100%' height='100%' fill='white'/>\n";

    // Осі
    f << "<line x1='"<<L<<"' y1='"<<(T+AxH)<<"' x2='"<<(L+AxW)<<"' y2='"<<(T+AxH)<<"' stroke='black'/>\n";
    f << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(T+AxH)<<"' stroke='black'/>\n";
    f << "<text x='"<<(W/2-40)<<"' y='"<<(H-10)<<"' font-size='12'>w_phys</text>\n";
    f << "<text x='10' y='"<<(T+AxH/2)<<"' transform='rotate(-90 10,"<<(T+AxH/2)<<")' font-size='12'>MAE, deg</text>\n";

    auto poly = [&](const std::vector<std::pair<double,double>>& v,
                    const char* color){
        if(v.size()<2) return;
        f << "<polyline fill='none' stroke='"<<color<<"' stroke-width='2' points='";
        for(auto& p : v){
            f << X(p.first) << "," << Y(p.second) << " ";
        }
        f << "'/>\n";
        for(auto& p : v){
            f << "<circle cx='"<<X(p.first)<<"' cy='"<<Y(p.second)<<"' r='3' fill='"<<color<<"'/>\n";
        }
    };

    poly(sweep1, "steelblue"); // ns=1
    poly(sweepM, "red");       // ns=3

    // Легенда
    int lx = L + 10;
    int ly = T + 10;
    f << "<rect x='"<<lx<<"' y='"<<ly<<"' width='220' height='50' fill='white' stroke='black'/>\n";
    f << "<line x1='"<<(lx+10)<<"' y1='"<<(ly+15)<<"' x2='"<<(lx+40)<<"' y2='"<<(ly+15)<<"' stroke='steelblue' stroke-width='2'/>\n";
    f << "<text x='"<<(lx+50)<<"' y='"<<(ly+19)<<"' font-size='12'>MLP/PINN, ns=1</text>\n";
    f << "<line x1='"<<(lx+10)<<"' y1='"<<(ly+35)<<"' x2='"<<(lx+40)<<"' y2='"<<(ly+35)<<"' stroke='red' stroke-width='2'/>\n";
    f << "<text x='"<<(lx+50)<<"' y='"<<(ly+39)<<"' font-size='12'>MLP/PINN, ns=3</text>\n";

    f << "</svg>\n";
}

// SVG: MAE vs SNR, окрема крива на кожен тест (key = name + nsrc + flags)
static void svg_plot_mae_vs_snr(const std::vector<ExpResult>& R,
                                const std::string& path="autoexp_mae_vs_snr.svg")
{
    if (R.empty()) return;

    struct Pt { double x; double y; };
    std::map<std::string, std::vector<Pt>> curves;

    auto key_of = [](const ExpResult& r){
        std::ostringstream ss;
        ss << r.name
           << " |ns=" << r.nsrc
           << " |mh=" << r.multihead
           << " |phys=" << r.phys_mode
           << " |w_phys=" << r.w_phys
           << " |w_att="  << r.w_att
           << " |add_inp="<< r.additional_inputs;
        return ss.str();
    };

    double xmin=+1e9, xmax=-1e9, ymin=+1e9, ymax=-1e9;
    for(const auto& r : R){
        auto k = key_of(r);
        curves[k].push_back({r.snr_db, r.mae_deg});
        xmin = std::min(xmin, r.snr_db);
        xmax = std::max(xmax, r.snr_db);
        ymin = std::min(ymin, r.mae_deg);
        ymax = std::max(ymax, r.mae_deg);
    }
    if(!(xmax>xmin)) { xmin -= 1.0; xmax += 1.0; }
    if(!(ymax>ymin)) { ymin = 0.0; ymax = ymin + 1.0; }

    // sort points by SNR for each curve
    for(auto& kv : curves){
        auto& pts = kv.second;
        std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b){ return a.x < b.x; });
    }

    const int W=1100, H=650;
    const int L=70, Rm=20, T=40, B=70;
    auto X = [&](double x){ return L + (W-L-Rm) * (x - xmin) / (xmax - xmin); };
    auto Y = [&](double y){ return H-B - (H-T-B) * (y - ymin) / (ymax - ymin); };

    std::ofstream f(path);
    f << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
    f << "<rect width='100%' height='100%' fill='white'/>\n";

    // axes
    f << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-Rm)<<"' y2='"<<(H-B)<<"' stroke='black'/>\n";
    f << "<line x1='"<<L<<"' y1='"<<T<<"'    x2='"<<L<<"'      y2='"<<(H-B)<<"' stroke='black'/>\n";
    f << "<text x='"<< (W/2-60) <<"' y='"<<(H-15)<<"' font-size='14'>SNR (dB)</text>\n";
    f << "<text x='10' y='20' font-size='14'>MAE (deg)</text>\n";

    // ticks X (integer)
    for(int sn = (int)std::floor(xmin); sn <= (int)std::ceil(xmax); ++sn){
        double xx = X(sn);
        f << "<line x1='"<<xx<<"' y1='"<<(H-B)<<"' x2='"<<xx<<"' y2='"<<(H-B+6)<<"' stroke='black'/>\n";
        f << "<text x='"<<(xx-8)<<"' y='"<<(H-B+22)<<"' font-size='11'>"<<sn<<"</text>\n";
    }
    // ticks Y (5 ticks)
    for(int i=0;i<=5;i++){
        double v = ymin + (ymax-ymin)*i/5.0;
        double yy = Y(v);
        f << "<line x1='"<<(L-6)<<"' y1='"<<yy<<"' x2='"<<L<<"' y2='"<<yy<<"' stroke='black'/>\n";
        f << "<text x='12' y='"<<(yy+4)<<"' font-size='11'>"<<fmt(v,2)<<"</text>\n";
        f << "<line x1='"<<L<<"' y1='"<<yy<<"' x2='"<<(W-Rm)<<"' y2='"<<yy<<"' stroke='#ddd'/>\n";
    }

    // palette
    std::vector<std::string> col = {
        "#d62728","#1f77b4","#2ca02c","#ff7f0e","#9467bd","#8c564b",
        "#e377c2","#7f7f7f","#bcbd22","#17becf"
    };

    int ci=0;
    int legx = L+10;
    int legy = T+10;
    int legdy = 16;
    int legmaxh = H - T - B - 20;
    int legcolw = 520;
    int legcol = 0;
    int legrow = 0;

    for(const auto& kv : curves){
        const auto& name = kv.first;
        const auto& pts  = kv.second;
        if(pts.size() < 1) continue;
        std::string c = col[ci % (int)col.size()];
        ci++;

        // polyline
        std::ostringstream poly;
        for(const auto& p : pts){
            poly << X(p.x) << "," << Y(p.y) << " ";
        }
        f << "<polyline fill='none' stroke='"<<c<<"' stroke-width='2' points='"<<poly.str()<<"'/>\n";
        // points
        for(const auto& p : pts){
            f << "<circle cx='"<<X(p.x)<<"' cy='"<<Y(p.y)<<"' r='3' fill='"<<c<<"'/>\n";
        }

        // legend (2 columns)
        int lx = legx + legcol*legcolw;
        int ly = legy + legrow*legdy;
        f << "<line x1='"<<lx<<"' y1='"<<(ly-4)<<"' x2='"<<(lx+30)<<"' y2='"<<(ly-4)<<"' stroke='"<<c<<"' stroke-width='3'/>\n";
        f << "<text x='"<<(lx+36)<<"' y='"<<ly<<"' font-size='11'>"<<name<<"</text>\n";
        legrow++;
        if(legrow*legdy > legmaxh){
            legrow = 0;
            legcol++;
        }
    }

    f << "</svg>\n";
}

// Додатковий невеликий запуск тренування multihead-мережі з заданими nsrc і w_phys
// Повертає MAE (deg) по multihead (st.mae_deg_mh)
static double run_pinn_sweep(const Args& baseA, int nsrc, double w_phys)
{
    Args A = baseA;
    A.nsrc_max  = nsrc;
    A.multihead = 1;
    A.w_phys    = w_phys;
    A.compare   = 0;   // без CTM, щоб прискорити sweep
    A.auto_exp  = 0;

    std::cerr<<"\033[36m[SWEEP]\033[0m ns="<<nsrc<<"  w_phys="<<w_phys
             <<" epochs="<<A.epochs<<" lr="<<A.lr<<"\n";

    RNG rng(A.seed);
    MicGeom geom = MicGeom::equilateral(A.d);

    FeatConf F; F.nfft=A.nfft; F.fs=A.fs; F.fmax=A.fmax;
    F.scale = A.feat_scale;
    F.phat  = (A.feat_phat!=0);
    F.norm_mode       = A.feat_norm;
    F.feat_norm       = F.norm_mode;
    F.zscore_online   = (A.feat_zscore_online != 0);
    F.feat_zscore_online = F.zscore_online;
    F.useAdditionalInputs = A.additionalInputs;

    SynthConf S; S.fs=A.fs; S.nfft=A.nfft; S.nsamp=A.nfft; S.snr_db=A.snr; S.d=A.d;
    S.reverb_echoes=A.reverb_echoes;
    S.reverb_decay=A.reverb_decay;
    S.reverb_delay_min_ms=A.reverb_delay_min_ms;
    S.reverb_delay_max_ms=A.reverb_delay_max_ms;

    auto shp = infer_shape(F);
    int inDim  = shp.total();
    int outDim = A.slots * slot_out_dim(A.no_amp, A.emb_dim);

    auto Dtr  = make_dataset(A.train, geom, S, F, rng, A.nsrc_max);
    auto Dval = make_dataset(A.val,   geom, S, F, rng, A.nsrc_max);

    MLP net(inDim, A.h1, A.h2, outDim); net.set_layout(A.no_amp, A.emb_dim);

    Timer ttr;
    for(int e=1; e<=A.epochs; ++e){
        train_epoch_multihead(net, Dtr, geom, S, A.batch, (float)A.lr, rng, A.slots, A);
    }
    double train_time = ttr.sec();

    Timer tv;
    auto st = validate_multihead(net, Dval, geom, F, S, A.slots, A.th_s);
    double val_time = tv.sec();

    double mae = st.mae_deg_mh;
    std::cerr<<"\033[35m[SWEEP-RESULT]\033[0m ns="<<nsrc
             <<" w_phys="<<w_phys
             <<" MAE="<<fmt(mae,2)<<"°"
             <<" (train="<<fmt(train_time,1)<<"s, val="<<fmt(val_time,1)<<"s)\n";
    return mae;
}

// записати всі експерименти у csv
static double metric_f1(int tp, int fp, int fn);
static void write_exp_csv_meanstd(const vector<ExpResult>& meanR,
                           const vector<ExpResult>& stdR,
                           int repeats,
                           const string& path="exp_results_meanstd.csv"){
    ofstream f(path);
    f << std::setprecision(17);
    f << "method,nsrc,snr_db,phys_mode,w_phys,w_phase,w_att,additional_inputs,repeats,"
         "mae_mean,mae_std,medae_mean,medae_std,tp_mean,tp_std,fp_mean,fp_std,fn_mean,fn_std,"
         "pmae_tp_mean,pmae_tp_std,f1_5_mean,f1_5_std,f1_10_mean,f1_10_std,f1_30_mean,f1_30_std,pmae5_mean,pmae5_std,pmae10_mean,pmae10_std,pmae30_mean,pmae30_std,"
         "amp_mae_mean,amp_mae_std,train_time_mean,train_time_std,val_time_mean,val_time_std,"
         "seq_mae_mean,seq_mae_std,slot_switch_mean,slot_switch_std,slot_stability_mean,slot_stability_std\n";
    size_t N = meanR.size();
    for(size_t i=0;i<N;i++){
        const auto& m = meanR[i];
        const auto& s = (i<stdR.size()? stdR[i] : meanR[i]);
        f << m.name << "," << m.nsrc << ","
          << m.snr_db << ","
          << m.phys_mode << ","
          << m.w_phys << ","
          << m.w_phase << ","
          << m.w_att << ","
          << m.additional_inputs << ","
          << repeats << ","
          << m.mae_deg << "," << s.mae_deg << ","
          << m.medae_deg << "," << s.medae_deg << ","
          << m.tp_avg << "," << m.tp_sd << ","
          << m.fp_avg << "," << m.fp_sd << ","
          << m.fn_avg << "," << m.fn_sd << ","
          << m.pmae_tp_avg << "," << m.pmae_tp_sd << ","
          << m.f1_5_avg << "," << m.f1_5_sd << "," << m.f1_10_avg << "," << m.f1_10_sd << "," << m.f1_30_avg << "," << m.f1_30_sd << ","
          << m.pmae5_avg << "," << m.pmae5_sd << "," << m.pmae10_avg << "," << m.pmae10_sd << "," << m.pmae30_avg << "," << m.pmae30_sd << ","
          << m.amp_mae << "," << s.amp_mae << ","
          << m.train_time << "," << s.train_time << ","
          << m.val_time << "," << s.val_time << ","
          << m.seq_mae_deg << "," << s.seq_mae_deg << ","
          << m.slot_switch_rate << "," << s.slot_switch_rate << ","
          << m.slot_stability << "," << s.slot_stability
          << "\n";
    }
}

static double metric_precision(int tp, int fp);
static double metric_recall(int tp, int fn);
static double metric_f1(int tp, int fp, int fn);
void write_exp_csv(const vector<ExpResult>& R, const string& path="exp_results.csv"){
    ofstream f(path);
    f << std::setprecision(17);
    f << "method,repeat,nsrc,snr_db,phys_mode,w_phys,w_phase,w_att,additional_inputs,"
         "mae_deg,medae_deg,tp,fp,fn,precision,recall,f1,"
         "pmae_tp,tp5,fp5,fn5,f1_5,mae_tp5,pmae5,tp10,fp10,fn10,f1_10,mae_tp10,pmae10,tp30,fp30,fn30,f1_30,mae_tp30,pmae30,"
         "amp_mae,train_time,val_time,"
         "seq_mae_deg,slot_switch_rate,slot_stability\n";
    for(const auto& r: R){
        f << r.name << "," << r.repeat << "," << r.nsrc << ","
          << r.snr_db << ","
          << r.phys_mode << ","
          << r.w_phys << ","
          << r.w_phase << ","
          << r.w_att << ","
          << r.additional_inputs << ","
          << r.mae_deg << "," << r.medae_deg << ","
          << r.tp << "," << r.fp << "," << r.fn << ","
          << metric_precision(r.tp,r.fp) << "," << metric_recall(r.tp,r.fn) << ","
          << metric_f1(r.tp,r.fp,r.fn) << ","
          << r.pmae_tp << ","
          << r.tp5 << "," << r.fp5 << "," << r.fn5 << "," << metric_f1(r.tp5,r.fp5,r.fn5) << "," << r.mae_tp5 << "," << (((r.tp5+r.fn5)>0)?(r.mae_tp5*r.tp5+90.0*r.fn5)/(r.tp5+r.fn5):0.0) << ","
          << r.tp10 << "," << r.fp10 << "," << r.fn10 << "," << metric_f1(r.tp10,r.fp10,r.fn10) << "," << r.mae_tp10 << "," << (((r.tp10+r.fn10)>0)?(r.mae_tp10*r.tp10+90.0*r.fn10)/(r.tp10+r.fn10):0.0) << ","
          << r.tp30 << "," << r.fp30 << "," << r.fn30 << "," << metric_f1(r.tp30,r.fp30,r.fn30) << "," << r.mae_tp30 << "," << (((r.tp30+r.fn30)>0)?(r.mae_tp30*r.tp30+90.0*r.fn30)/(r.tp30+r.fn30):0.0) << ","
          << r.amp_mae << ","
          << r.train_time << "," << r.val_time << ","
          << r.seq_mae_deg << "," << r.slot_switch_rate << "," << r.slot_stability
          << "\n";
    }
}

static double metric_precision(int tp, int fp){ return (tp+fp)>0 ? (double)tp/(double)(tp+fp) : 0.0; }
static double metric_recall(int tp, int fn){ return (tp+fn)>0 ? (double)tp/(double)(tp+fn) : 0.0; }
static double metric_f1(int tp, int fp, int fn){
    double p = metric_precision(tp, fp), r = metric_recall(tp, fn);
    return (p+r)>0.0 ? 2.0*p*r/(p+r) : 0.0;
}

static long long mlp_param_count(int inDim, int h1, int h2, int outDim){
    return (long long)h1*inDim + h1 + (long long)h2*h1 + h2 + (long long)outDim*h2 + outDim;
}

static FeatConf make_feat_conf_from_args(const Args& A){
    FeatConf F;
    F.nfft=A.nfft; F.hop=A.nfft/2; F.fs=A.fs; F.fmax=A.fmax;
    F.scale=A.feat_scale; F.phat=(A.feat_phat!=0);
    F.norm_mode=A.feat_norm; F.feat_norm=F.norm_mode;
    F.zscore_online=(A.feat_zscore_online!=0); F.feat_zscore_online=F.zscore_online;
    F.useAdditionalInputs=A.additionalInputs;
    return F;
}

static SynthConf make_synth_conf_from_args(const Args& A){
    SynthConf S;
    S.fs=A.fs; S.nfft=A.nfft; S.nsamp=A.nfft; S.snr_db=A.snr; S.d=A.d;
    S.c=343.0; S.f0=1000.0;
    S.reverb_echoes=A.reverb_echoes;
    S.reverb_decay=A.reverb_decay;
    S.reverb_delay_min_ms=A.reverb_delay_min_ms;
    S.reverb_delay_max_ms=A.reverb_delay_max_ms;
    S.use_rir=A.use_rir;
    S.room_lx=A.room_lx; S.room_ly=A.room_ly; S.room_lz=A.room_lz;
    S.rir_rt60=A.rir_rt60; S.rir_order=A.rir_order;
    S.src_dist=A.src_dist; S.array_z=A.array_z;
    S.rir_steady_state=A.rir_steady_state; S.rir_az_bins=A.rir_az_bins;
    S.f0=A.f0;
    return S;
}

static ValStats validate_gcc_multisource(const Dataset& D, const MicGeom& geom, const FeatConf& F, const SynthConf& S, double tol_deg=30.0, GccWeight gcc_wt=GccWeight::PHAT){
    ValStats st; st.n=(int)D.items.size();
    double mae_sum=0.0; int mae_cnt=0; int count_ok=0;
    double mae_sum_matched_tp=0.0;
    std::vector<double> gcc_all_err;
    Timer tv;
    for(size_t ii=0; ii<D.items.size(); ++ii){
        const auto& sm = D.items[ii];
        double tau12 = gcc_tau_weighted(sm.sig[0], sm.sig[1], F.nfft, F.fs, gcc_wt);
        double tau13 = gcc_tau_weighted(sm.sig[0], sm.sig[2], F.nfft, F.fs, gcc_wt);
        double tau23 = gcc_tau_weighted(sm.sig[1], sm.sig[2], F.nfft, F.fs, gcc_wt);
        auto u = direction_from_taus(geom, S.c, tau12, tau13, tau23);
        int N=(int)sm.u_gt.size();
        if(N==1) count_ok++;

        // GCC reports a single dominant-peak direction. Score it with the SAME
        // one-to-one optimal matching used for SRP and the neural models, so that
        // this single prediction is matched to exactly one reference and the
        // remaining sources become false negatives. Note this does NOT fully remove
        // the best-of-N effect from the matched MAE itself: the single GCC estimate
        // is still compared against its nearest reference, so its matched MAE stays
        // optimistic as N grows. The missed sources are accounted for only through
        // recall / F1 and the FN-penalized pMAE, which is why those are the primary
        // detection metrics rather than matched MAE.
        std::vector<std::array<double,2>> preds = { { u[0], u[1] } };

        // Detection: TP if the single prediction matches some source within tol.
        auto tp_matches = optimal_angle_matches(preds, sm.u_gt, tol_deg);
        int matches = (int)tp_matches.size();
        st.tp += matches;
        st.fp += max(0, (int)preds.size() - matches);
        st.fn += max(0, N - matches);
        { double es=0.0; for(const auto&m:tp_matches) es+=m.angle_deg; mae_sum_matched_tp += es; }

        // Multi-threshold detection (5/10/30 deg).
        {
            const double tols[3]={5.0,10.0,30.0};
            for(int ti=0;ti<3;++ti){
                auto mm=optimal_angle_matches(preds, sm.u_gt, tols[ti]);
                int tp2=(int)mm.size(); double es=0.0; for(const auto&m:mm) es+=m.angle_deg;
                st.tp_at[ti]+=tp2; st.fp_at[ti]+=max(0,(int)preds.size()-tp2);
                st.fn_at[ti]+=max(0,N-tp2); st.mae_tp_at[ti]+=es;
            }
        }

        // Threshold-independent matched MAE: one-to-one, no tolerance, so a
        // single prediction is compared against exactly one (its nearest) source.
        auto all_matches = optimal_angle_matches(preds, sm.u_gt, 180.0);
        for(const auto& m : all_matches){ mae_sum += m.angle_deg; mae_cnt++; gcc_all_err.push_back(m.angle_deg); }

        if(D.items.size() >= 1000 && ((ii+1) % std::max<size_t>(1, D.items.size()/20) == 0))
            progress_bar(ii, D.items.size(), tv.sec(), "[val/gcc]");
    }
    if(D.items.size() >= 1000) progress_done(tv.sec(), "[val/gcc]");
    st.mae_deg_gcc = mae_cnt>0 ? mae_sum/(double)mae_cnt : 0.0;
    st.mae_deg_mh_best = st.mae_deg_gcc;
    if(!gcc_all_err.empty()){ std::sort(gcc_all_err.begin(),gcc_all_err.end()); size_t n=gcc_all_err.size();
        st.med_deg_mh = (n%2)? gcc_all_err[n/2] : 0.5*(gcc_all_err[n/2-1]+gcc_all_err[n/2]); }
    else st.med_deg_mh = 0.0;
    st.err_hist = gcc_all_err;
    st.count_acc = (double)count_ok / max(1, st.n);
    { long N_GT=(long)st.tp+st.fn; st.pmae_tp = N_GT>0 ? (mae_sum_matched_tp + 90.0*st.fn)/(double)N_GT : 0.0; }
    return st;
}


// SRP-PHAT grid-search multi-peak baseline.
// This is a stronger classical multi-source baseline than single-peak GCC-PHAT:
// it builds a spatial response over azimuth and extracts several separated peaks.
static vector<double> gcc_phat_corr_real(const vector<double>& x, const vector<double>& y, int nfft){
    int N = nfft;
    vector<cd> X(N), Y(N);
    for(int i=0;i<N;i++){
        X[i] = cd(i<(int)x.size()?x[i]:0.0, 0.0);
        Y[i] = cd(i<(int)y.size()?y[i]:0.0, 0.0);
    }
    fft(X,false); fft(Y,false);
    vector<cd> R(N);
    for(int i=0;i<N;i++){
        cd num = X[i] * conj(Y[i]);
        double mag = abs(num);
        R[i] = (mag>1e-12? num/mag : cd(0.0,0.0));
    }
    fft(R,true);
    vector<double> out(N);
    for(int i=0;i<N;i++) out[i]=R[i].real();
    return out;
}

static inline double corr_at_lag_linear(const vector<double>& R, double lag_samples){
    const int N=(int)R.size();
    if(N<=0 || !std::isfinite(lag_samples)) return 0.0;
    // GCC correlation is circular. Convert signed lag to [0,N).
    while(lag_samples < 0.0) lag_samples += N;
    while(lag_samples >= (double)N) lag_samples -= N;
    int i0=(int)floor(lag_samples);
    int i1=(i0+1)%N;
    double a=lag_samples-(double)i0;
    return (1.0-a)*R[i0] + a*R[i1];
}

// Geometry-consistency map: unlike the SRP sum, which adds the three pairwise
// correlations, this measures whether all three microphone pairs AGREE on a
// direction. A true source is consistent across every pair; a phantom peak
// (arising from the sum of unrelated pair correlations) is not. We take, per
// azimuth, the geometric mean of the (clipped) pairwise correlations, which is
// high only when EVERY pair supports that direction and collapses if any pair
// disagrees. This is a genuine physical prior distinct from the SRP sum.
static std::vector<float> build_geom_consistency_map(const Sample& sm, const MicGeom& geom,
                                                     const FeatConf& F, const SynthConf& S,
                                                     int grid_points){
    grid_points = std::max(90, grid_points);
    auto R01 = gcc_phat_corr_real(sm.sig[0], sm.sig[1], F.nfft);
    auto R02 = gcc_phat_corr_real(sm.sig[0], sm.sig[2], F.nfft);
    auto R12 = gcc_phat_corr_real(sm.sig[1], sm.sig[2], F.nfft);
    std::vector<float> m(grid_points, 0.0f);
    double best=1e-12;
    for(int g=0; g<grid_points; ++g){
        double az = -PI + (2.0*PI*(double)g)/(double)grid_points;
        auto u = unit_from_angle(az);
        double c01 = corr_at_lag_linear(R01, expected_tau_ij(geom,S.c,0,1,u)*F.fs);
        double c02 = corr_at_lag_linear(R02, expected_tau_ij(geom,S.c,0,2,u)*F.fs);
        double c12 = corr_at_lag_linear(R12, expected_tau_ij(geom,S.c,1,2,u)*F.fs);
        // clip to non-negative and take geometric mean: consistency, not sum.
        double a=std::max(0.0,c01), b=std::max(0.0,c02), cc=std::max(0.0,c12);
        double gm = std::cbrt(a*b*cc);
        if(!std::isfinite(gm)) gm=0.0;
        m[g]=(float)gm; best=std::max(best,gm);
    }
    for(int g=0; g<grid_points; ++g) m[g]=(float)(m[g]/best); // normalize to [0,1]
    return m;
}

// Target heatmap: sum of narrow circular Gaussian bumps at the true azimuths.
static std::vector<float> srp_target_heatmap(const std::vector<std::array<double,2>>& u_gt,
                                             int G, double sigma_bins){
    std::vector<float> t(G,0.0f);
    for(const auto& u : u_gt){
        double az = atan2(u[1], u[0]);            // (-pi,pi]
        double gc = (az + PI)/(2.0*PI) * (double)G; // fractional bin
        for(int g=0; g<G; ++g){
            double d = (double)g - gc;
            // circular distance
            while(d >  G/2.0) d -= G;
            while(d < -G/2.0) d += G;
            float v = (float)std::exp(-0.5*d*d/(sigma_bins*sigma_bins));
            if(v>t[g]) t[g]=v;                     // max-combine overlapping bumps
        }
    }
    return t;
}

// Extract up to max_peaks azimuth directions from a refined heatmap (circular
// local maxima above a relative threshold, min-separated).
static std::vector<std::array<double,2>> srp_heatmap_peaks(const std::vector<float>& h,
                                                           int max_peaks, double rel_thr,
                                                           double min_sep_deg){
    const int G=(int)h.size();
    float best=-1e30f; for(float v:h) best=std::max(best,v);
    struct Pk{int idx; float v;};
    std::vector<Pk> pk;
    for(int g=0; g<G; ++g){
        int gm=(g-1+G)%G, gp=(g+1)%G;
        if(h[g]>=h[gm] && h[g]>=h[gp] && h[g]>=best*(float)rel_thr) pk.push_back({g,h[g]});
    }
    std::sort(pk.begin(),pk.end(),[](const Pk&a,const Pk&b){return a.v>b.v;});
    std::vector<std::array<double,2>> out;
    std::vector<int> chosen;
    double min_sep = min_sep_deg*PI/180.0;
    for(const auto& p : pk){
        double az = -PI + (2.0*PI*(double)p.idx)/(double)G;
        bool ok=true;
        for(int ci : chosen){
            double az2 = -PI + (2.0*PI*(double)ci)/(double)G;
            double dd=fabs(az-az2); if(dd>PI) dd=2*PI-dd;
            if(dd<min_sep){ ok=false; break; }
        }
        if(!ok) continue;
        out.push_back({std::cos(az), std::sin(az)});
        chosen.push_back(p.idx);
        if((int)out.size()>=max_peaks) break;
    }
    if(out.empty()){
        int ib=(int)(std::max_element(h.begin(),h.end())-h.begin());
        double az=-PI+(2.0*PI*(double)ib)/(double)G;
        out.push_back({std::cos(az),std::sin(az)});
    }
    return out;
}

// Build a fixed-size SRP-PHAT angular power map (the steered-response over an
// azimuth grid). This is the "image" input to the physics-informed CNN: each
// grid bin holds the phase-transformed steered response toward that azimuth.
// The map is peak-normalized to [0,1] so the network sees a scale-free profile.
static std::vector<float> build_srp_map(const Sample& sm, const MicGeom& geom,
                                        const FeatConf& F, const SynthConf& S,
                                        int grid_points){
    grid_points = std::max(90, grid_points);
    auto R01 = gcc_phat_corr_real(sm.sig[0], sm.sig[1], F.nfft);
    auto R02 = gcc_phat_corr_real(sm.sig[0], sm.sig[2], F.nfft);
    auto R12 = gcc_phat_corr_real(sm.sig[1], sm.sig[2], F.nfft);
    std::vector<float> m(grid_points, 0.0f);
    double best=-1e300, worst=1e300;
    for(int g=0; g<grid_points; ++g){
        double az = -PI + (2.0*PI*(double)g)/(double)grid_points;
        auto u = unit_from_angle(az);
        double t01 = expected_tau_ij(geom,S.c,0,1,u) * F.fs;
        double t02 = expected_tau_ij(geom,S.c,0,2,u) * F.fs;
        double t12 = expected_tau_ij(geom,S.c,1,2,u) * F.fs;
        double sc = corr_at_lag_linear(R01,t01) + corr_at_lag_linear(R02,t02) + corr_at_lag_linear(R12,t12);
        if(!std::isfinite(sc)) sc = 0.0;
        m[g]=(float)sc;
        best=std::max(best,sc); worst=std::min(worst,sc);
    }
    // peak-normalize to [0,1]
    double rng = (best>worst)? (best-worst) : 1.0;
    for(int g=0; g<grid_points; ++g) m[g] = (float)((m[g]-worst)/rng);
    return m;
}


// ============================================================================
// Full complex cross-spectral operator constraint.
//
// This implements the finite-dimensional forward model used in
// "A Cross-Spectral Mixture Operator for Multi-Source Acoustic Localization":
//
//   Y_{p,l} = sum_k a_{k,l} exp(-i omega_l tau_p(u_k)),  a_{k,l} >= 0.
//
// Unlike build_geom_consistency_map(), this code does not reduce the data to
// PHAT delays or a scalar consistency mask.  It retains the complex
// cross-spectrum across microphone pairs and frequencies.  For a predicted set
// of directions it solves the small non-negative least-squares problem for the
// nuisance spectral weights a_{k,l}, then differentiates the residual with
// respect to locally soft-argmaxed CNN peak directions.  The NNLS solution is
// treated as a stop-gradient nuisance estimate (variable-projection style).
// ============================================================================
struct CrossSpectralObservation {
    vector<int> bins;
    vector<double> omega;
    vector<array<cd,3>> y; // per selected frequency: pairs (0,1),(0,2),(1,2)
    // Frequency-smoothed magnitude-squared coherence, averaged across the
    // three microphone pairs. Unlike phase-loop closure, this remains
    // informative for a single FFT frame because the estimate averages a
    // small neighbourhood of frequency bins.
    vector<double> coherence;
};

static CrossSpectralObservation build_cross_spectral_observation(const Sample& sm,
                                                                  const FeatConf& F,
                                                                  int keep_bins,
                                                                  int welch_nfft=0,
                                                                  double precedence_ms=0.0){
    CrossSpectralObservation O;
    const int fullN=F.nfft;
    if(sm.sig.size()<3 || fullN<=0) return O;
    // method 3: precedence window — emphasize the first `precedence_ms` of the
    // frame (the direct wavefront, which arrives before reflections). A raised
    // half-cosine taper multiplies the signal so late samples are suppressed.
    // LIMITATION: on a single analysis frame this discards most of the signal
    // energy (a few ms of a >20 ms frame), which hurts the cross-spectral
    // estimate; with Welch segmentation later segments are fully zeroed. The
    // method is included for completeness of the ablation, but it is expected to
    // be weak here and is not recommended outside very short-frame settings.
    const int precN = (precedence_ms>0.0)? (int)std::llround(precedence_ms*1e-3*F.fs) : 0;
    int N=(welch_nfft>0 && welch_nfft<=fullN)?welch_nfft:fullN;
    // Keep FFT implementation assumptions explicit.
    if((N&(N-1))!=0) N=fullN;
    const int hop=(N<fullN)?max(1,N/2):N;
    vector<double> win(N,1.0);
    if(N<fullN){
        for(int n=0;n<N;++n) win[n]=0.5-0.5*cos(2.0*PI*(double)n/(double)max(1,N-1));
    }
    int maxBin=(int)floor(F.fmax*(double)N/F.fs);
    maxBin=max(1,min(N/2,maxBin));
    vector<array<cd,3>> csd(maxBin+1,{cd(0,0),cd(0,0),cd(0,0)});
    vector<array<double,3>> psd(maxBin+1,{0.0,0.0,0.0});
    int frames=0;
    for(int off=0; off+N<=fullN; off+=hop){
        vector<vector<cd>> X(3,vector<cd>(N,cd(0,0)));
        for(int m=0;m<3;++m){
            for(int n=0;n<N;++n){
                int q=off+n;
                double v=(q<(int)sm.sig[m].size())?sm.sig[m][q]:0.0;
                double pw=1.0;
                if(precN>0){
                    if(q>=precN) pw=0.0;                    // suppress post-direct samples
                    else pw=0.5-0.5*cos(PI*(double)(precN-q)/(double)precN); // taper toward the onset
                }
                X[m][n]=cd(v*win[n]*pw,0.0);
            }
            fft(X[m],false);
        }
        for(int b=1;b<=maxBin;++b){
            csd[b][0]+=X[0][b]*conj(X[1][b]);
            csd[b][1]+=X[0][b]*conj(X[2][b]);
            csd[b][2]+=X[1][b]*conj(X[2][b]);
            psd[b][0]+=norm(X[0][b]);
            psd[b][1]+=norm(X[1][b]);
            psd[b][2]+=norm(X[2][b]);
        }
        ++frames;
        if(N==fullN) break;
    }
    if(frames<=0) return O;
    for(int b=1;b<=maxBin;++b){
        for(auto&v:csd[b]) v/=(double)frames;
        for(auto&v:psd[b]) v/=(double)frames;
    }

    // Estimate pairwise MSC with local frequency smoothing. A raw
    // single-bin/single-frame estimate is identically one, so it cannot
    // distinguish coherent direct-path bins from reverberant/noisy bins.
    // Smoothing over neighbouring bins gives a non-degenerate estimate while
    // keeping the experiment usable with the original one-frame protocol.
    vector<double> bin_coherence(maxBin+1,1.0);
    static const int cpairs[3][2]={{0,1},{0,2},{1,2}};
    const int coh_radius=2;
    for(int b=1;b<=maxBin;++b){
        double avg=0.0;
        for(int p=0;p<3;++p){
            cd sij(0.0,0.0); double sii=0.0,sjj=0.0;
            int lo=max(1,b-coh_radius),hi=min(maxBin,b+coh_radius);
            for(int q=lo;q<=hi;++q){
                sij+=csd[q][p];
                sii+=psd[q][cpairs[p][0]];
                sjj+=psd[q][cpairs[p][1]];
            }
            double msc=norm(sij)/max(1e-30,sii*sjj);
            avg+=max(0.0,min(1.0,msc));
        }
        bin_coherence[b]=avg/3.0;
    }

    struct BinE{ int b; double e; };
    vector<BinE> ranked; ranked.reserve(maxBin);
    for(int b=1;b<=maxBin;++b){
        double e=norm(csd[b][0])+norm(csd[b][1])+norm(csd[b][2]);
        if(std::isfinite(e) && e>1e-24) ranked.push_back({b,e});
    }
    sort(ranked.begin(),ranked.end(),[](const BinE&a,const BinE&b){
        if(a.e!=b.e) return a.e>b.e; return a.b<b.b;
    });
    keep_bins=max(1,min(keep_bins,(int)ranked.size()));
    ranked.resize(keep_bins);
    sort(ranked.begin(),ranked.end(),[](const BinE&a,const BinE&b){return a.b<b.b;});
    O.bins.reserve(ranked.size()); O.omega.reserve(ranked.size()); O.y.reserve(ranked.size()); O.coherence.reserve(ranked.size());
    for(const auto& be:ranked){
        int b=be.b; array<cd,3> yy=csd[b];
        // The per-frequency global scale is absorbed by the nuisance amplitudes.
        // Pair-to-pair complex ratios, which contain the operator information,
        // remain intact.
        double scale=sqrt(norm(yy[0])+norm(yy[1])+norm(yy[2]));
        if(!(scale>1e-18) || !std::isfinite(scale)) continue;
        for(auto&v:yy) v/=scale;
        O.bins.push_back(b);
        O.omega.push_back(2.0*PI*(double)b*F.fs/(double)N);
        O.y.push_back(yy);
        O.coherence.push_back(bin_coherence[b]);
    }
    return O;
}

static array<double,2> pair_baseline_2d(const MicGeom& geom,int p){
    static const int pairs[3][2]={{0,1},{0,2},{1,2}};
    int i=pairs[p][0],j=pairs[p][1];
    return {geom.pos[i][0]-geom.pos[j][0],geom.pos[i][1]-geom.pos[j][1]};
}

static cd cross_spectral_atom(const MicGeom& geom,double c,int pair,double omega,
                              const array<double,2>&u){
    auto b=pair_baseline_2d(geom,pair);
    // tau_ij=-(b.u)/c and X_i conj(X_j)=exp(-i omega tau_ij).
    double phase=-omega*dot2(b,u)/c;
    return cd(cos(phase),sin(phase));
}


// Isotropic 3-D diffuse-field coherence for two omnidirectional microphones.
// gamma_ij(omega)=sinc(omega*d_ij/c).  Its non-negative coefficient is a
// nuisance estimate of late reverberant energy.  When that coefficient is zero,
// the model reduces exactly to the direct-path operator.
static cd cross_spectral_diffuse_atom(const MicGeom& geom,double c,int pair,double omega){
    auto b=pair_baseline_2d(geom,pair);
    double d=hypot(b[0],b[1]);
    double x=omega*d/max(1e-9,c);
    double g=(fabs(x)<1e-10)?1.0:sin(x)/x;
    return cd(g,0.0);
}

static double pseudo_huber_loss_from_sq(double sq,double delta){
    if(delta<=0.0) return 0.5*sq;
    double d2=delta*delta;
    return d2*(sqrt(1.0+sq/d2)-1.0);
}

static double pseudo_huber_grad_weight_from_sq(double sq,double delta){
    if(delta<=0.0) return 1.0;
    return 1.0/sqrt(1.0+sq/(delta*delta));
}

static bool solve_dense_small(vector<vector<double>> A,vector<double> b,vector<double>&x){
    const int n=(int)b.size(); x.assign(n,0.0);
    if(n==0) return true;
    for(int col=0;col<n;++col){
        int piv=col;
        for(int r=col+1;r<n;++r) if(fabs(A[r][col])>fabs(A[piv][col])) piv=r;
        if(fabs(A[piv][col])<1e-12) return false;
        if(piv!=col){ swap(A[piv],A[col]); swap(b[piv],b[col]); }
        double d=A[col][col];
        for(int j=col;j<n;++j) A[col][j]/=d; b[col]/=d;
        for(int r=0;r<n;++r) if(r!=col){
            double f=A[r][col]; if(fabs(f)<1e-20) continue;
            for(int j=col;j<n;++j) A[r][j]-=f*A[col][j];
            b[r]-=f*b[col];
        }
    }
    x=b; return true;
}

struct NnlsSmallResult { vector<double> a; double residual=1e300; };

static NnlsSmallResult solve_cross_spectral_nnls(const array<cd,3>&y,
                                                  const vector<array<cd,3>>&phi,
                                                  double ridge){
    const int K=(int)phi.size();
    NnlsSmallResult best; best.a.assign(K,0.0);
    best.residual=norm(y[0])+norm(y[1])+norm(y[2]); // feasible all-zero NNLS solution
    if(K<=0) return best;
    const int masks=1<<K;
    for(int mask=1;mask<masks;++mask){
        vector<int> act; for(int k=0;k<K;++k) if(mask&(1<<k)) act.push_back(k);
        const int q=(int)act.size();
        vector<vector<double>> H(q,vector<double>(q,0.0));
        vector<double> rhs(q,0.0),sol;
        for(int a=0;a<q;++a){
            int ka=act[a];
            for(int p=0;p<3;++p) rhs[a]+=real(conj(phi[ka][p])*y[p]);
            for(int b=0;b<q;++b){
                int kb=act[b];
                for(int p=0;p<3;++p) H[a][b]+=real(conj(phi[ka][p])*phi[kb][p]);
            }
            H[a][a]+=max(0.0,ridge);
        }
        if(!solve_dense_small(H,rhs,sol)) continue;
        bool positive=true; for(double v:sol) if(v < -1e-10 || !std::isfinite(v)){positive=false;break;}
        if(!positive) continue;
        vector<double> aa(K,0.0); for(int a=0;a<q;++a) aa[act[a]]=max(0.0,sol[a]);
        double r=0.0;
        for(int p=0;p<3;++p){ cd pred(0,0); for(int k=0;k<K;++k) pred+=aa[k]*phi[k][p]; r+=norm(pred-y[p]); }
        if(r<best.residual){ best.residual=r; best.a=aa; }
    }
    if(!std::isfinite(best.residual)){
        best.a.assign(K,0.0); best.residual=norm(y[0])+norm(y[1])+norm(y[2]);
    }
    return best;
}

static vector<int> top_peak_indices_fixed(const vector<float>&h,int count,double min_sep_deg){
    const int G=(int)h.size(); vector<int> cand;
    for(int g=0;g<G;++g){ int gm=(g-1+G)%G,gp=(g+1)%G; if(h[g]>=h[gm] && h[g]>=h[gp]) cand.push_back(g); }
    if((int)cand.size()<count){ cand.resize(G); iota(cand.begin(),cand.end(),0); }
    sort(cand.begin(),cand.end(),[&](int a,int b){ if(h[a]!=h[b])return h[a]>h[b]; return a<b; });
    vector<int> out; const double minsep=min_sep_deg*PI/180.0;
    for(int g:cand){
        double az=-PI+2.0*PI*(double)g/(double)G; bool ok=true;
        for(int q:out){ double bz=-PI+2.0*PI*(double)q/(double)G; if(fabs(ang_diff_rad((float)az,(float)bz))<minsep){ok=false;break;} }
        if(ok) out.push_back(g);
        if((int)out.size()>=count) break;
    }
    while((int)out.size()<count){
        int g=(out.empty()?0:(out.back()+max(1,G/count))%G); out.push_back(g);
    }
    return out;
}

struct SoftPeak2D {
    array<double,2> u{1.0,0.0};
    array<double,2> v{1.0,0.0};
    double vnorm=1.0;
    vector<int> idx;
    vector<double> prob;
};

static SoftPeak2D local_soft_peak(const vector<float>&out,int center,int radius,double temperature){
    SoftPeak2D S; const int G=(int)out.size(); temperature=max(1e-4,temperature);
    double zmax=-1e300;
    for(int d=-radius;d<=radius;++d){int g=SrpCNN::wrap(center+d,G);zmax=max(zmax,(double)out[g]/temperature);}
    double zsum=0.0; S.v={0.0,0.0};
    for(int d=-radius;d<=radius;++d){
        int g=SrpCNN::wrap(center+d,G); double q=exp((double)out[g]/temperature-zmax);
        double az=-PI+2.0*PI*(double)g/(double)G;
        S.idx.push_back(g); S.prob.push_back(q); zsum+=q;
        S.v[0]+=q*cos(az); S.v[1]+=q*sin(az);
    }
    if(zsum<=0) zsum=1.0;
    S.v[0]/=zsum; S.v[1]/=zsum; for(double&q:S.prob)q/=zsum;
    S.vnorm=hypot(S.v[0],S.v[1]);
    if(S.vnorm<1e-8){ double az=-PI+2.0*PI*(double)center/(double)G; S.u={cos(az),sin(az)}; S.v=S.u; S.vnorm=1.0; }
    else S.u={S.v[0]/S.vnorm,S.v[1]/S.vnorm};
    return S;
}

struct CrossSpectralLossResult {
    double loss=0.0;
    vector<float> grad;
    vector<array<double,2>> dirs;
};

static CrossSpectralLossResult cross_spectral_operator_loss_grad(
        const vector<float>&out,const CrossSpectralObservation&O,const MicGeom&geom,
        double c,int nsrc,int peak_window,double temperature,double ridge,double min_sep_deg,
        bool use_diffuse=false,double huber_delta=0.0){
    CrossSpectralLossResult R; const int G=(int)out.size(); R.grad.assign(G,0.0f);
    if(G==0 || O.y.empty() || nsrc<=0) return R;
    auto centers=top_peak_indices_fixed(out,nsrc,min_sep_deg);
    vector<SoftPeak2D> peaks; peaks.reserve(nsrc);
    for(int g:centers){peaks.push_back(local_soft_peak(out,g,peak_window,temperature));R.dirs.push_back(peaks.back().u);}
    vector<array<double,2>> gu(nsrc,{0.0,0.0});
    const double invL=1.0/max<size_t>(1,O.y.size());
    for(size_t l=0;l<O.y.size();++l){
        vector<array<cd,3>> phi(nsrc+(use_diffuse?1:0));
        for(int k=0;k<nsrc;++k) for(int p=0;p<3;++p)
            phi[k][p]=cross_spectral_atom(geom,c,p,O.omega[l],peaks[k].u);
        if(use_diffuse) for(int p=0;p<3;++p)
            phi[nsrc][p]=cross_spectral_diffuse_atom(geom,c,p,O.omega[l]);
        auto nn=solve_cross_spectral_nnls(O.y[l],phi,ridge);
        array<cd,3> pred={cd(0,0),cd(0,0),cd(0,0)};
        for(int p=0;p<3;++p) for(size_t k=0;k<phi.size();++k) pred[p]+=nn.a[k]*phi[k][p];
        double sq=0.0; for(int p=0;p<3;++p) sq+=norm(pred[p]-O.y[l][p]);
        sq/=3.0;
        R.loss+=pseudo_huber_loss_from_sq(sq,huber_delta)*invL;
        const double robust_w=pseudo_huber_grad_weight_from_sq(sq,huber_delta);
        const double grad_scale=robust_w/(3.0*max<size_t>(1,O.y.size()));
        for(int p=0;p<3;++p){
            cd e=pred[p]-O.y[l][p];
            auto b=pair_baseline_2d(geom,p);
            for(int k=0;k<nsrc;++k){
                if(nn.a[k]<=0) continue;
                cd common=nn.a[k]*phi[k][p]*cd(0.0,-O.omega[l]/c);
                cd dx=common*b[0],dy=common*b[1];
                gu[k][0]+=real(conj(e)*dx)*grad_scale;
                gu[k][1]+=real(conj(e)*dy)*grad_scale;
            }
        }
    }
    // Backpropagate through each local circular soft-argmax.
    for(int k=0;k<nsrc;++k){
        const auto&S=peaks[k]; const auto&u=S.u;
        double ug=gu[k][0]*u[0]+gu[k][1]*u[1];
        array<double,2> gv={(gu[k][0]-ug*u[0])/S.vnorm,(gu[k][1]-ug*u[1])/S.vnorm};
        for(size_t j=0;j<S.idx.size();++j){
            int g=S.idx[j]; double az=-PI+2.0*PI*(double)g/(double)G;
            array<double,2>d={cos(az),sin(az)};
            double dotv=gv[0]*(d[0]-S.v[0])+gv[1]*(d[1]-S.v[1]);
            R.grad[g]+=(float)(S.prob[j]*dotv/max(1e-4,temperature));
        }
    }
    return R;
}

struct CrossSpectralFitSummary {
    double residual=1e9;        // mean squared complex residual
    double robust_residual=1e9; // pseudo-Huber aggregate used for ranking
    double direct_fraction=0.0; // fitted direct energy / (direct + diffuse energy)
};

// Options controlling the four reverberation-robustness methods. Passed by value
// so existing callers keep working via the defaulted overload below.
struct CrossSpectralFitOpts {
    bool use_diffuse=false;
    double huber_delta=0.0;
    bool subband_gate=false;      // method 1: soft per-bin weight = exp(-sq/median)
    bool coherence_weight=false;  // method 4: weight bin by inter-pair MSC estimate
    int  n_reflect=0;             // method 2: extra free directional reflection atoms
    // (method 3 acts on the observation, handled in build_cross_spectral_observation)
};

static CrossSpectralFitSummary cross_spectral_fit_for_dirs_opt(
        const CrossSpectralObservation&O,const MicGeom&geom,double c,
        const vector<array<double,2>>&dirs,double ridge,const CrossSpectralFitOpts&opt){
    CrossSpectralFitSummary S;
    if(O.y.empty() || dirs.empty()) return S;
    const bool use_diffuse=opt.use_diffuse; const double huber_delta=opt.huber_delta;
    size_t L=O.y.size();
    vector<double> persq(L,0.0), w(L,1.0);
    double ed=0.0,en=0.0;
    for(size_t l=0;l<L;++l){
        // method 2: extra reflection atoms on a coarse azimuth grid, offset from
        // the source directions by half a grid step so they model reflected energy
        // arriving from other directions rather than duplicating the sources.
        // Cap reflection atoms: with only 3 microphone pairs the per-bin system
        // has 3 complex equations, so many free atoms make it underdetermined and
        // the 2^K NNLS enumeration explodes. Keep the dictionary tractable.
        const int nref=max(0,min(opt.n_reflect,3));
        vector<array<double,2>> refl; refl.reserve(nref);
        for(int r=0;r<nref;++r){
            double az=-PI + (2.0*PI)*((double)r+0.5)/(double)nref;
            refl.push_back({az,0.0});
        }
        const size_t nsrc_a=dirs.size(), nref_a=refl.size();
        vector<array<cd,3>> phi(nsrc_a+nref_a+(use_diffuse?1:0));
        for(size_t k=0;k<nsrc_a;++k) for(int p=0;p<3;++p)
            phi[k][p]=cross_spectral_atom(geom,c,p,O.omega[l],dirs[k]);
        for(size_t k=0;k<nref_a;++k) for(int p=0;p<3;++p)
            phi[nsrc_a+k][p]=cross_spectral_atom(geom,c,p,O.omega[l],refl[k]);
        if(use_diffuse) for(int p=0;p<3;++p)
            phi[nsrc_a+nref_a][p]=cross_spectral_diffuse_atom(geom,c,p,O.omega[l]);
        auto nn=solve_cross_spectral_nnls(O.y[l],phi,ridge);
        array<cd,3> pd={cd(0,0),cd(0,0),cd(0,0)},pn={cd(0,0),cd(0,0),cd(0,0)};
        for(int p=0;p<3;++p){
            for(size_t k=0;k<nsrc_a;++k) pd[p]+=nn.a[k]*phi[k][p];
            // reflection + diffuse energy both count as nuisance (not direct)
            for(size_t k=0;k<nref_a;++k) pn[p]+=nn.a[nsrc_a+k]*phi[nsrc_a+k][p];
            if(use_diffuse) pn[p]+=nn.a[nsrc_a+nref_a]*phi[nsrc_a+nref_a][p];
            ed+=norm(pd[p]); en+=norm(pn[p]);
        }
        double sq=0.0; for(int p=0;p<3;++p) sq+=norm(pd[p]+pn[p]-O.y[l][p]);
        sq/=3.0; persq[l]=sq;
        // method 4: down-weight bins with low frequency-smoothed MSC.
        if(opt.coherence_weight){
            double coh=(l<O.coherence.size())?O.coherence[l]:1.0;
            w[l]*=max(0.0,min(1.0,coh));
        }
    }
    // method 1: subband gate — soft per-bin weight from each bin's own residual,
    // relative to the robust median residual, so clean bins dominate the score.
    if(opt.subband_gate){
        vector<double> tmp=persq; std::sort(tmp.begin(),tmp.end());
        double med=tmp.empty()?1.0:tmp[tmp.size()/2]; if(med<1e-18) med=1e-18;
        for(size_t l=0;l<L;++l) w[l]*=std::exp(-persq[l]/med);
    }
    double wsum=0.0, raw=0.0, rob=0.0;
    for(size_t l=0;l<L;++l){
        double wl=w[l]; wsum+=wl;
        raw+=wl*persq[l];
        rob+=wl*pseudo_huber_loss_from_sq(persq[l],huber_delta);
    }
    if(wsum<1e-18) wsum=(double)L;
    S.residual=raw/wsum;
    S.robust_residual=rob/wsum;
    S.direct_fraction=ed/max(1e-15,ed+en);
    return S;
}

// Global switches for methods 1,2,4 (set once from Args before the run). They are
// merged into the classic overload so existing rerank call sites pick them up
// without threading a new parameter through every signature.
static bool  g_cs_subband_gate=false;
static bool  g_cs_coherence_weight=false;
static int   g_cs_n_reflect=0;

static CrossSpectralFitSummary cross_spectral_fit_for_dirs(
        const CrossSpectralObservation&O,const MicGeom&geom,double c,
        const vector<array<double,2>>&dirs,double ridge,bool use_diffuse=false,
        double huber_delta=0.0){
    CrossSpectralFitOpts opt; opt.use_diffuse=use_diffuse; opt.huber_delta=huber_delta;
    opt.subband_gate=g_cs_subband_gate;
    opt.coherence_weight=g_cs_coherence_weight;
    opt.n_reflect=g_cs_n_reflect;
    return cross_spectral_fit_for_dirs_opt(O,geom,c,dirs,ridge,opt);
}

static double cross_spectral_residual_for_dirs(const CrossSpectralObservation&O,
                                                const MicGeom&geom,double c,
                                                const vector<array<double,2>>&dirs,double ridge,
                                                bool use_diffuse=false,double huber_delta=0.0){
    auto f=cross_spectral_fit_for_dirs(O,geom,c,dirs,ridge,use_diffuse,huber_delta);
    return huber_delta>0.0?f.robust_residual:f.residual;
}

struct CrossSpectralRerankResult {
    vector<array<double,2>> dirs;
    double residual=1e9;
    double direct_fraction=0.0;
    double mismatch=1e9;
};

static CrossSpectralRerankResult cross_spectral_rerank_result(
        const vector<float>&score,const CrossSpectralObservation&O,
        const MicGeom&geom,double c,int nsrc,int candidates,double min_sep_deg,double ridge,
        bool use_diffuse=false,double huber_delta=0.0){
    const int G=(int)score.size(); candidates=max(nsrc,min(candidates,G));
    auto idx=top_peak_indices_fixed(score,candidates,max(1.0,min_sep_deg*0.35));
    vector<array<double,2>> cand; cand.reserve(idx.size());
    for(int g:idx){double az=-PI+2.0*PI*(double)g/(double)G;cand.push_back({cos(az),sin(az)});}
    CrossSpectralRerankResult best; vector<int> pick;
    function<void(int,int)> rec=[&](int start,int need){
        if(need==0){
            vector<array<double,2>> d; for(int q:pick)d.push_back(cand[q]);
            auto f=cross_spectral_fit_for_dirs(O,geom,c,d,ridge,use_diffuse,huber_delta);
            double rr=(huber_delta>0.0)?f.robust_residual:f.residual;
            if(rr<best.residual){
                best.residual=rr; best.dirs=d; best.direct_fraction=f.direct_fraction;
                best.mismatch=rr/max(0.05,f.direct_fraction);
            }
            return;
        }
        for(int i=start;i<=(int)cand.size()-need;++i){
            bool separated=true;
            for(int q:pick){
                double a=angle_from_unit(cand[i]),b=angle_from_unit(cand[q]);
                if(fabs(ang_diff_rad((float)a,(float)b)) < min_sep_deg*PI/180.0){separated=false;break;}
            }
            if(!separated) continue;
            pick.push_back(i);rec(i+1,need-1);pick.pop_back();
        }
    };
    rec(0,nsrc);
    if(best.dirs.empty()){
        auto base=top_peak_indices_fixed(score,nsrc,min_sep_deg);
        for(int g:base){double az=-PI+2.0*PI*(double)g/(double)G;best.dirs.push_back({cos(az),sin(az)});}
    }
    return best;
}

static vector<array<double,2>> cross_spectral_rerank(const vector<float>&score,
                                                     const CrossSpectralObservation&O,
                                                     const MicGeom&geom,double c,int nsrc,
                                                     int candidates,double min_sep_deg,double ridge,
                                                     bool use_diffuse=false,double huber_delta=0.0){
    return cross_spectral_rerank_result(score,O,geom,c,nsrc,candidates,min_sep_deg,ridge,
                                        use_diffuse,huber_delta).dirs;
}

static vector<array<double,2>> cross_spectral_hybrid_rerank(
        const vector<float>&score,const CrossSpectralObservation&O,const MicGeom&geom,double c,
        int nsrc,int candidates,double min_sep_deg,double ridge,bool use_diffuse,
        double huber_delta,double gate,double fallback_rel_threshold){
    auto rr=cross_spectral_rerank_result(score,O,geom,c,nsrc,candidates,min_sep_deg,ridge,
                                         use_diffuse,huber_delta);
    if(rr.mismatch<=gate) return rr.dirs;
    return srp_heatmap_peaks(score,nsrc,fallback_rel_threshold,min_sep_deg);
}

static vector<array<double,2>> srp_phat_multipeak_dirs(const Sample& sm, const MicGeom& geom,
                                                       const FeatConf& F, const SynthConf& S,
                                                       int max_peaks,
                                                       int grid_points=720,
                                                       double rel_threshold=0.55,
                                                       double min_sep_deg=12.0)
{
    max_peaks=max(1,max_peaks);
    grid_points=max(90,grid_points);
    auto R01 = gcc_phat_corr_real(sm.sig[0], sm.sig[1], F.nfft);
    auto R02 = gcc_phat_corr_real(sm.sig[0], sm.sig[2], F.nfft);
    auto R12 = gcc_phat_corr_real(sm.sig[1], sm.sig[2], F.nfft);

    vector<double> score(grid_points,0.0);
    double best=-1e300;
    for(int g=0; g<grid_points; ++g){
        double az = -PI + (2.0*PI*(double)g)/(double)grid_points;
        auto u = unit_from_angle(az);
        double t01 = expected_tau_ij(geom,S.c,0,1,u) * F.fs;
        double t02 = expected_tau_ij(geom,S.c,0,2,u) * F.fs;
        double t12 = expected_tau_ij(geom,S.c,1,2,u) * F.fs;
        double sc = corr_at_lag_linear(R01,t01) + corr_at_lag_linear(R02,t02) + corr_at_lag_linear(R12,t12);
        score[g]=sc;
        if(std::isfinite(sc)) best=max(best,sc);
    }
    if(!std::isfinite(best)) return {};

    struct Peak{int idx; double score;};
    vector<Peak> peaks;
    for(int g=0; g<grid_points; ++g){
        int gm=(g-1+grid_points)%grid_points;
        int gp=(g+1)%grid_points;
        bool local = (score[g] >= score[gm] && score[g] >= score[gp]);
        if(!local) continue;
        if(score[g] < best*rel_threshold) continue;
        peaks.push_back({g,score[g]});
    }
    if(peaks.empty()){
        int ib=(int)(max_element(score.begin(), score.end()) - score.begin());
        peaks.push_back({ib, score[ib]});
    }
    sort(peaks.begin(), peaks.end(), [](const Peak& a,const Peak& b){return a.score>b.score;});

    vector<array<double,2>> dirs;
    const double min_sep_rad = min_sep_deg * PI / 180.0;
    for(const auto& pk: peaks){
        double az = -PI + (2.0*PI*(double)pk.idx)/(double)grid_points;
        bool ok=true;
        for(const auto& d: dirs){
            double az2=angle_from_unit(d);
            if(fabs(ang_diff_rad((float)az,(float)az2)) < min_sep_rad){ ok=false; break; }
        }
        if(!ok) continue;
        auto u=unit_from_angle(az);
        dirs.push_back({u[0],u[1]});
        if((int)dirs.size()>=max_peaks) break;
    }
    return dirs;
}

static ValStats validate_srp_phat_multisource(const Dataset& D, const MicGeom& geom,
                                              const FeatConf& F, const SynthConf& S,
                                              int max_peaks, double tol_deg=30.0,
                                              int grid_points=720,
                                              double rel_threshold=0.55,
                                              double min_sep_deg=12.0)
{
    ValStats st; st.n=(int)D.items.size();
    double mae_sum=0.0; int mae_cnt=0;
    double srp_mae_tp_sum=0.0;
    std::vector<double> srp_all_err;
    Timer tv;
    for(size_t ii=0; ii<D.items.size(); ++ii){
        const auto& sm=D.items[ii];
        auto preds = srp_phat_multipeak_dirs(sm, geom, F, S, max_peaks, grid_points, rel_threshold, min_sep_deg);
        const int N=(int)sm.u_gt.size();

        // Greedy one-to-one matching by angular distance under tolerance.
        auto tp_matches = optimal_angle_matches(preds, sm.u_gt, tol_deg);
        int matches=(int)tp_matches.size();
        st.tp += matches;
        st.fp += max(0, (int)preds.size()-matches);
        st.fn += max(0, N-matches);
        { double es=0.0; for(const auto&m:tp_matches) es+=m.angle_deg; srp_mae_tp_sum += es; }
        {
            const double tols[3]={5.0,10.0,30.0};
            for(int ti=0;ti<3;++ti){
                auto mm=optimal_angle_matches(preds, sm.u_gt, tols[ti]);
                int tp2=(int)mm.size(); double es=0.0; for(const auto&m:mm) es+=m.angle_deg;
                st.tp_at[ti]+=tp2; st.fp_at[ti]+=max(0,(int)preds.size()-tp2);
                st.fn_at[ti]+=max(0,N-tp2); st.mae_tp_at[ti]+=es;
            }
        }

        // Threshold-independent localization summary: optimal one-to-one matched MAE
        // without the tolerance. This avoids allowing one SRP peak to explain several GTs.
        auto all_matches = optimal_angle_matches(preds, sm.u_gt, 180.0);
        for(const auto& m: all_matches){
            mae_sum += m.angle_deg;
            mae_cnt++;
            srp_all_err.push_back(m.angle_deg);
        }
        if(D.items.size() >= 1000 && ((ii+1) % std::max<size_t>(1, D.items.size()/20) == 0))
            progress_bar(ii, D.items.size(), tv.sec(), "[val/srp]");
    }
    if(D.items.size() >= 1000) progress_done(tv.sec(), "[val/srp]");
    st.mae_deg_gcc = mae_cnt>0 ? mae_sum/(double)mae_cnt : 0.0;
    st.mae_deg_mh_best = st.mae_deg_gcc;
    if(!srp_all_err.empty()){ std::sort(srp_all_err.begin(),srp_all_err.end()); size_t n=srp_all_err.size();
        st.med_deg_mh = (n%2)? srp_all_err[n/2] : 0.5*(srp_all_err[n/2-1]+srp_all_err[n/2]); }
    else st.med_deg_mh = 0.0;
    st.err_hist = srp_all_err;
    { long N_GT=(long)st.tp+st.fn; st.pmae_tp = N_GT>0 ? (srp_mae_tp_sum + 90.0*st.fn)/(double)N_GT : 0.0; }
    return st;
}

static double metric_precision(int tp, int fp);
static double metric_recall(int tp, int fn);
static double metric_f1(int tp, int fp, int fn);

struct ArticleCfg { string name; bool gcc; PhysMode phys; double wphys; double wphase; int feat_norm; bool phat; };

static ExpResult run_article_cfg_once(Args A, const ArticleCfg& C, int nsrc, double snr_db,
                                      int rep, const string& tag,
                                      double d_train_scale=1.0, double d_val_scale=1.0,
                                      int reverb_train=0, int reverb_val=0,
                                      int train_nsrc_max_override=-1,
                                      int val_nsrc_max_override=-1,
                                      int val_exact_nsrc=0,
                                      double val_snr_db=1e9)  // 1e9 => same as train snr_db
{
    // val_snr_db lets low-SNR generalization use a DIFFERENT test SNR than train
    // (true distribution shift). Default 1e9 keeps train==val for all other runs.
    const double snr_train = snr_db;
    const double snr_val   = (val_snr_db < 1e8 ? val_snr_db : snr_db);
    const int train_nsrc_max = (train_nsrc_max_override > 0 ? train_nsrc_max_override : nsrc);
    const int val_nsrc_max   = (val_nsrc_max_override   > 0 ? val_nsrc_max_override   : nsrc);
    const int reported_nsrc  = (val_exact_nsrc > 0 ? val_exact_nsrc : val_nsrc_max);
    A.nsrc_max=train_nsrc_max; A.multihead=1; A.compare=0; A.feat_norm=C.feat_norm; A.feat_phat=C.phat?1:0;
    A.phys_mode=C.phys; A.w_phys=C.wphys; A.w_phase=C.wphase;

    RNG rng_train((unsigned)(A.seed + 1000003u*(unsigned)(rep+1) + 17u*(unsigned)train_nsrc_max));
    RNG rng_val((unsigned)(A.seed + 2000003u*(unsigned)(rep+1) + 31u*(unsigned)reported_nsrc));

    MicGeom geom_train = MicGeom::equilateral(A.d*d_train_scale);
    MicGeom geom_val   = MicGeom::equilateral(A.d*d_val_scale);
    FeatConf F = make_feat_conf_from_args(A);
    SynthConf S_train = make_synth_conf_from_args(A);
    SynthConf S_val   = make_synth_conf_from_args(A);
    S_train.snr_db=snr_train; S_val.snr_db=snr_val;
    S_train.d=A.d*d_train_scale; S_val.d=A.d*d_val_scale;
    S_train.reverb_echoes=reverb_train; S_val.reverb_echoes=reverb_val;

    ExpResult r;
    r.name=C.name; r.repeat=rep; r.nsrc=reported_nsrc; r.snr_db=snr_val;
    r.train_snr_db=snr_train; r.val_snr_db=snr_val;
    r.multihead=C.gcc?0:1; r.phys_mode=phys_mode_to_cstr(C.phys);
    r.w_phys=C.wphys; r.w_phase=C.wphase; r.w_att=A.w_att; r.additional_inputs=A.additionalInputs?1:0;

    cerr << "[ARTICLE_RUN] tag=" << tag << " method=" << C.name
         << " rep=" << rep << " nsrc=" << nsrc << " snr=" << snr_db
         << " train=" << A.train << " val=" << A.val << "\n";

    cerr << "[ARTICLE_RUN] generating validation dataset...\n";
    Timer t_gen_val;
    Dataset Dval = (val_exact_nsrc > 0)
        ? make_dataset_exact_sources((size_t)A.val, geom_val, S_val, F, rng_val, val_exact_nsrc)
        : make_dataset((size_t)A.val, geom_val, S_val, F, rng_val, val_nsrc_max);
    r.gen_val_time = t_gen_val.sec();
    r.val_samples = (int)Dval.items.size();
    cerr << "[ARTICLE_RUN] validation dataset ready: " << Dval.items.size()
         << " samples, gen_time=" << r.gen_val_time << "s\n";

    if(C.gcc){
        Timer tv;
        ValStats st;
        if(C.name == "srp_phat_multipeak"){
            cerr << "[ARTICLE_RUN] validating SRP-PHAT multi-peak...\n";
            st = validate_srp_phat_multisource(Dval, geom_val, F, S_val, A.slots, 5.0,
                                               /*grid_points=*/720,
                                               /*rel_threshold=*/0.55,
                                               /*min_sep_deg=*/12.0);
        }else{
            // GCC family: pick the weighting from the method name.
            GccWeight wt = GccWeight::PHAT;
            if(C.name=="gcc_cc")        wt = GccWeight::CC;
            else if(C.name=="gcc_roth") wt = GccWeight::ROTH;
            else if(C.name=="gcc_scot") wt = GccWeight::SCOT;
            else                        wt = GccWeight::PHAT; // gcc_phat / gcc
            cerr << "[ARTICLE_RUN] validating GCC (" << C.name << ")...\n";
            st = validate_gcc_multisource(Dval, geom_val, F, S_val, 5.0, wt);
        }
        r.mae_deg=st.mae_deg_gcc; r.medae_deg=st.mae_deg_gcc;
        r.tp=st.tp; r.fp=st.fp; r.fn=st.fn; r.val_time=tv.sec(); r.train_time=0.0;
        r.pmae_tp=st.pmae_tp;
        r.tp5=st.tp_at[0]; r.fp5=st.fp_at[0]; r.fn5=st.fn_at[0];
        r.tp10=st.tp_at[1]; r.fp10=st.fp_at[1]; r.fn10=st.fn_at[1];
        r.tp30=st.tp_at[2]; r.fp30=st.fp_at[2]; r.fn30=st.fn_at[2];
    r.mae_tp5 =(st.tp_at[0]>0? st.mae_tp_at[0]/st.tp_at[0]:0.0);
        r.mae_tp10=(st.tp_at[1]>0? st.mae_tp_at[1]/st.tp_at[1]:0.0);
        r.mae_tp30=(st.tp_at[2]>0? st.mae_tp_at[2]/st.tp_at[2]:0.0);
        r.inference_ms_per_sample = (r.val_samples>0 ? 1000.0*r.val_time/(double)r.val_samples : 0.0);
        r.validation_samples_per_sec = (r.val_time>0.0 ? (double)r.val_samples/r.val_time : 0.0);
        cerr << "[ARTICLE_DONE] method=" << C.name << " rep=" << rep
             << " nsrc=" << nsrc << " snr=" << snr_db
             << " mae=" << r.mae_deg << " f1=" << metric_f1(r.tp,r.fp,r.fn)
             << " val_time=" << r.val_time << "s"
             << " infer_ms=" << r.inference_ms_per_sample << "\n";
        dump_error_hist("article_error_hist.csv", C.name, nsrc, snr_db, rep, st.err_hist);
        return r;
    }

    cerr << "[ARTICLE_RUN] generating training dataset...\n";
    Timer t_gen_train;
    Dataset Dtr = make_dataset((size_t)A.train, geom_train, S_train, F, rng_train, train_nsrc_max);
    r.gen_train_time = t_gen_train.sec();
    r.train_samples = (int)Dtr.items.size();
    cerr << "[ARTICLE_RUN] training dataset ready: " << Dtr.items.size()
         << " samples, gen_time=" << r.gen_train_time << "s\n";
    auto shp=infer_shape(F);
    int inDim=shp.total();
    int outDim=A.slots * slot_out_dim(A.no_amp, A.emb_dim);
    // Repetition-dependent init seed, shared across method variants within the
    // same repetition (so paired comparisons see the same init) but different
    // between repetitions (so repeats are genuine independent initializations).
    const std::uint64_t init_seed = (std::uint64_t)A.seed + 900001ull*(std::uint64_t)(rep+1);
    MLP net(inDim, A.h1, A.h2, outDim, init_seed); net.set_layout(A.no_amp, A.emb_dim);
    Timer tt;
    for(int e=1; e<=A.epochs; ++e){
        train_epoch_multihead(net, Dtr, geom_train, S_train, A.batch, (float)A.lr, rng_train, A.slots, A);
    }
    r.train_time=tt.sec();
    cerr << "[ARTICLE_RUN] validating multi-head...\n";
    Timer tv;
    ValStats st = validate_multihead(net, Dval, geom_val, F, S_val, A.slots, A.th_s, 5.0);
    r.val_time=tv.sec();
    r.inference_ms_per_sample = (r.val_samples>0 ? 1000.0*r.val_time/(double)r.val_samples : 0.0);
    r.validation_samples_per_sec = (r.val_time>0.0 ? (double)r.val_samples/r.val_time : 0.0);
    r.train_ms_per_sample_epoch = (r.train_samples>0 && A.epochs>0 ? 1000.0*r.train_time/((double)r.train_samples*(double)A.epochs) : 0.0);
    r.mae_deg=st.mae_deg_mh_best; // unthresholded optimal one-to-one localization MAE
    r.medae_deg=st.med_deg_mh;
    r.tp=st.tp; r.fp=st.fp; r.fn=st.fn; r.amp_mae=st.amp_mae;
    r.pmae_tp = st.pmae_tp;
    r.tp5=st.tp_at[0]; r.fp5=st.fp_at[0]; r.fn5=st.fn_at[0];
    r.tp10=st.tp_at[1]; r.fp10=st.fp_at[1]; r.fn10=st.fn_at[1];
    r.tp30=st.tp_at[2]; r.fp30=st.fp_at[2]; r.fn30=st.fn_at[2];
    r.mae_tp5 =(st.tp_at[0]>0? st.mae_tp_at[0]/st.tp_at[0]:0.0);
    r.mae_tp10=(st.tp_at[1]>0? st.mae_tp_at[1]/st.tp_at[1]:0.0);
    r.mae_tp30=(st.tp_at[2]>0? st.mae_tp_at[2]/st.tp_at[2]:0.0);
    cerr << "[ARTICLE_DONE] method=" << C.name << " rep=" << rep
         << " nsrc=" << nsrc << " snr=" << snr_db
         << " mae=" << r.mae_deg << " f1=" << metric_f1(r.tp,r.fp,r.fn)
         << " train_time=" << r.train_time << "s val_time=" << r.val_time << "s"
         << " infer_ms=" << r.inference_ms_per_sample
         << " train_ms/sample/epoch=" << r.train_ms_per_sample_epoch << "\n";
    dump_error_hist("article_error_hist.csv", C.name, nsrc, snr_db, rep, st.err_hist, st.conf_hist);
    dump_amp_hist("article_amp_hist.csv", C.name, nsrc, snr_db, rep, st.amp_pred_hist, st.amp_gt_hist);
    return r;
}

static void write_article_extra_csv(const vector<ExpResult>& R, const string& path, const string& extra_header="", const vector<string>& extra_values={}){
    ofstream f(path);
    f << std::setprecision(17);
    f << "method,repeat,nsrc,snr_db,train_snr_db,val_snr_db,phys_mode,w_phys,w_phase,mae_deg,tp,fp,fn,precision,recall,f1"
      << ",pmae_tp,tp5,fp5,fn5,f1_5,pmae5,mae_tp5,tp10,fp10,fn10,f1_10,pmae10,mae_tp10,tp30,fp30,fn30,f1_30,pmae30,mae_tp30"
      << ",gen_train_time,gen_val_time,train_time,val_time,total_runtime_excl_generation,total_runtime_incl_generation"
      << ",train_samples,val_samples,inference_ms_per_sample,validation_samples_per_sec,train_ms_per_sample_epoch";
    if(!extra_header.empty()) f << "," << extra_header;
    f << "\n";
    for(size_t i=0;i<R.size();++i){
        const auto& r=R[i];
        const double total_excl_gen = r.train_time + r.val_time;
        const double total_incl_gen = r.gen_train_time + r.gen_val_time + r.train_time + r.val_time;
        f << r.name << "," << r.repeat << "," << r.nsrc << "," << r.snr_db << "," << r.train_snr_db << "," << r.val_snr_db << ","
          << r.phys_mode << "," << r.w_phys << "," << r.w_phase << "," << r.mae_deg << ","
          << r.tp << "," << r.fp << "," << r.fn << ","
          << metric_precision(r.tp,r.fp) << "," << metric_recall(r.tp,r.fn) << "," << metric_f1(r.tp,r.fp,r.fn) << ","
          << r.pmae_tp << ","
          << r.tp5 << "," << r.fp5 << "," << r.fn5 << "," << metric_f1(r.tp5,r.fp5,r.fn5) << "," << (( (r.tp5+r.fn5)>0)?(r.mae_tp5*r.tp5+90.0*r.fn5)/(r.tp5+r.fn5):0.0) << "," << r.mae_tp5 << ","
          << r.tp10 << "," << r.fp10 << "," << r.fn10 << "," << metric_f1(r.tp10,r.fp10,r.fn10) << "," << (( (r.tp10+r.fn10)>0)?(r.mae_tp10*r.tp10+90.0*r.fn10)/(r.tp10+r.fn10):0.0) << "," << r.mae_tp10 << ","
          << r.tp30 << "," << r.fp30 << "," << r.fn30 << "," << metric_f1(r.tp30,r.fp30,r.fn30) << "," << (( (r.tp30+r.fn30)>0)?(r.mae_tp30*r.tp30+90.0*r.fn30)/(r.tp30+r.fn30):0.0) << "," << r.mae_tp30 << ","
          << r.gen_train_time << "," << r.gen_val_time << "," << r.train_time << "," << r.val_time << ","
          << total_excl_gen << "," << total_incl_gen << ","
          << r.train_samples << "," << r.val_samples << "," << r.inference_ms_per_sample << ","
          << r.validation_samples_per_sec << "," << r.train_ms_per_sample_epoch;
        if(i<extra_values.size() && !extra_header.empty()) f << "," << extra_values[i];
        f << "\n";
    }
}

static double vec_mean(const vector<double>& v){
    if(v.empty()) return 0.0;
    double s=0.0; for(double x:v) s+=x;
    return s/(double)v.size();
}
static double vec_std(const vector<double>& v){
    if(v.size()<2) return 0.0;
    double m=vec_mean(v), s=0.0;
    for(double x:v){ double d=x-m; s+=d*d; }
    return sqrt(s/(double)(v.size()-1));
}

static string article_pretty_method_name(const string& s){
    if(s=="gcc_phat" || s=="gcc") return "GCC-PHAT";
    if(s=="gcc_cc")   return "GCC (CC)";
    if(s=="gcc_roth") return "GCC-ROTH";
    if(s=="gcc_scot") return "GCC-SCOT";
    if(s=="srp_phat_multipeak") return "SRP-PHAT multi-peak";
    if(s=="mlp_raw") return "MLP linear";  // features scaled by 1e-3, not truly raw
    if(s=="mlp_tanh") return "MLP tanh";
    if(s=="mlp_mh") return "MLP-MH";
    if(s=="pinn_geom") return "PINN-Geom";
    if(s=="pinn_phase") return "PINN-Phase";
    return s;
}
static string article_color_for_method(const string& s){
    if(s=="gcc_phat" || s=="gcc") return "#3F6FA3";
    if(s=="gcc_cc")   return "#6FA33F";
    if(s=="gcc_roth") return "#A3803F";
    if(s=="gcc_scot") return "#803FA3";
    if(s=="srp_phat_multipeak") return "#8A9BA8";
    if(s=="mlp_raw") return "#8B2E33";
    if(s=="mlp_tanh" || s=="mlp_mh") return "#C98A3B";
    if(s=="pinn_geom") return "#5C8A4A";
    if(s=="pinn_phase") return "#7E5A82";
    return "#7f7f7f";
}
// Penalized (all-source) MAE: matched error on detected sources, with every
// missed source charged a fixed penalty. This makes the metric comparable
// across methods with very different recall -- a single-peak estimator can no
// longer obtain a low score simply by reporting one easy source and ignoring
// the rest. ARTICLE_MISS_PENALTY_DEG = expected error of a random guess.
static const double ARTICLE_MISS_PENALTY_DEG = 90.0;
static double article_penalized_mae(const ExpResult& r){
    // Correct FN-penalized pMAE from thresholded TP (primary tolerance = 5 deg); not GOSPA.
    // r.pmae_tp is populated for learned models; for classical baselines it is
    // computed the same way from their (tp,fn) and matched-TP mean (mae_deg here
    // is the one-to-one matched mean, and at 5 deg tp counts the in-tolerance ones).
    if(r.pmae_tp > 0.0) return r.pmae_tp;
    long N_GT = (long)r.tp + (long)r.fn;
    if(N_GT<=0) return r.mae_deg;
    return (r.mae_deg*(double)r.tp + ARTICLE_MISS_PENALTY_DEG*(double)r.fn)/(double)N_GT;
}
static double article_metric_value(const ExpResult& r, const string& metric){
    if(metric=="mae") return r.mae_deg;
    if(metric=="pmae") return article_penalized_mae(r);
    if(metric=="f1") return metric_f1(r.tp,r.fp,r.fn);
    if(metric=="f1_5") return metric_f1(r.tp5,r.fp5,r.fn5);
    if(metric=="f1_10") return metric_f1(r.tp10,r.fp10,r.fn10);
    if(metric=="f1_30") return metric_f1(r.tp30,r.fp30,r.fn30);
    if(metric=="inference_ms") return r.inference_ms_per_sample;
    return 0.0;
}
static vector<string> article_methods(const vector<ExpResult>& R, vector<string> pref){
    vector<string> out; set<string> seen;
    for(const auto& p: pref) for(const auto& r:R) if(r.name==p && !seen.count(p)){ out.push_back(p); seen.insert(p); break; }
    for(const auto& r:R) if(!seen.count(r.name)){ out.push_back(r.name); seen.insert(r.name); }
    return out;
}
static pair<double,double> article_mean_std(const vector<ExpResult>& R, const string& method, int nsrc, const string& metric){
    vector<double> v; for(const auto& r:R) if(r.name==method && r.nsrc==nsrc) v.push_back(article_metric_value(r,metric));
    if(v.empty()) return {NAN,NAN}; return {vec_mean(v),vec_std(v)};
}
static void article_svg_begin(ofstream& f,int W,int H,const string& title){
    (void)title; // journal figures carry their caption in LaTeX, not on the canvas
    f<<"<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"' font-family='Liberation Serif, Times New Roman, serif'>\n";
    f<<"<rect width='100%' height='100%' fill='white'/>\n";
}
static void article_axes(ofstream& f,int W,int H,int L,int T,int R,int B,const string& xl,const string& yl,double ymin,double ymax){
    int X0=L,X1=W-R,Y0=T,Y1=H-B;
    f<<"<line x1='"<<X0<<"' y1='"<<Y1<<"' x2='"<<X1<<"' y2='"<<Y1<<"' stroke='black'/>\n";
    f<<"<line x1='"<<X0<<"' y1='"<<Y0<<"' x2='"<<X0<<"' y2='"<<Y1<<"' stroke='black'/>\n";
    f<<"<text x='"<<(X0+X1)/2<<"' y='"<<H-18<<"' text-anchor='middle' font-size='14'>"<<xl<<"</text>\n";
    f<<"<text x='20' y='"<<(Y0+Y1)/2<<"' transform='rotate(-90 20 "<<(Y0+Y1)/2<<")' text-anchor='middle' font-size='14'>"<<yl<<"</text>\n";
    for(int i=0;i<=5;i++){ double v=ymin+(ymax-ymin)*i/5.0; double y=Y1-(Y1-Y0)*i/5.0; f<<"<line x1='"<<X0-5<<"' y1='"<<y<<"' x2='"<<X0<<"' y2='"<<y<<"' stroke='black'/>\n"; f<<"<line x1='"<<X0<<"' y1='"<<y<<"' x2='"<<X1<<"' y2='"<<y<<"' stroke='#ddd'/>\n"; f<<"<text x='"<<X0-8<<"' y='"<<y+4<<"' text-anchor='end' font-size='11'>"<<fmt(v,2)<<"</text>\n"; }
}
static void article_legend(ofstream& f,const vector<string>& methods,int x,int y){
    int h=14+18*(int)methods.size(); f<<"<rect x='"<<x<<"' y='"<<y<<"' width='230' height='"<<h<<"' fill='white' stroke='gray'/>\n"; int yy=y+17;
    for(const auto& m:methods){ string c=article_color_for_method(m); f<<"<line x1='"<<x+10<<"' y1='"<<yy-4<<"' x2='"<<x+35<<"' y2='"<<yy-4<<"' stroke='"<<c<<"' stroke-width='4'/>\n"; f<<"<text x='"<<x+42<<"' y='"<<yy<<"' font-size='12'>"<<article_pretty_method_name(m)<<"</text>\n"; yy+=18; }
}
static void article_plot_bar_metric(const vector<ExpResult>& R,int nsrc,const vector<string>& methods,const string& metric,const string& title,const string& ylabel,const string& path){
    double ymax=0; for(auto&m:methods){ auto p=article_mean_std(R,m,nsrc,metric); if(isfinite(p.first)) ymax=max(ymax,p.first+max(0.0,p.second)); } if(!(ymax>0)) ymax=1; ymax*=1.15;
    if(metric=="f1") ymax=min(1.0,max(0.2,ymax));
    const int W=1250,H=680,L=80,T=70,Rm=280,B=170; double X0=L,X1=W-Rm,Y1=H-B,Y0=T; auto Y=[&](double v){return Y1-(Y1-Y0)*(v/ymax);};
    ofstream f(path); if(!f.is_open()) return; article_svg_begin(f,W,H,title); article_axes(f,W,H,L,T,Rm,B,"Method",ylabel,0,ymax);
    double gw=(X1-X0)/max(1.0,(double)methods.size()), bw=gw*0.45;
    for(size_t i=0;i<methods.size();++i){ auto p=article_mean_std(R,methods[i],nsrc,metric); if(!isfinite(p.first)) continue; double x=X0+i*gw+gw*0.275,y=Y(p.first),h=Y1-y,xc=x+bw/2; string c=article_color_for_method(methods[i]); f<<"<rect x='"<<x<<"' y='"<<y<<"' width='"<<bw<<"' height='"<<h<<"' fill='"<<c<<"' stroke='black' stroke-width='0.5'/>\n"; double yt=Y(min(ymax,p.first+p.second)), yb=Y(max(0.0,p.first-p.second)); f<<"<line x1='"<<xc<<"' y1='"<<yt<<"' x2='"<<xc<<"' y2='"<<yb<<"' stroke='black'/>\n"; f<<"<line x1='"<<xc-5<<"' y1='"<<yt<<"' x2='"<<xc+5<<"' y2='"<<yt<<"' stroke='black'/>\n"; f<<"<line x1='"<<xc-5<<"' y1='"<<yb<<"' x2='"<<xc+5<<"' y2='"<<yb<<"' stroke='black'/>\n"; double tx=X0+i*gw+gw*0.5; f<<"<text x='"<<tx<<"' y='"<<H-B+70<<"' font-size='11' text-anchor='end' transform='rotate(-35 "<<tx<<" "<<H-B+70<<")'>"<<article_pretty_method_name(methods[i])<<"</text>\n"; }
    article_legend(f,methods,W-260,T+10); f<<"</svg>\n";
}
static void article_plot_fig1_mae_by_method(const vector<ExpResult>& R,int multi_nsrc,const string& path="Fig1.svg"){
    auto methods=article_methods(R,{"gcc_phat","srp_phat_multipeak","mlp_raw","mlp_tanh","pinn_geom","pinn_phase"}); double ymax=0; for(auto&m:methods){auto a=article_mean_std(R,m,1,"pmae"); auto b=article_mean_std(R,m,multi_nsrc,"pmae"); if(isfinite(a.first)) ymax=max(ymax,a.first+a.second); if(isfinite(b.first)) ymax=max(ymax,b.first+b.second);} if(!(ymax>0)) ymax=1; ymax*=1.15; const int W=1300,H=720,L=80,T=70,Rm=280,B=170; double X0=L,X1=W-Rm,Y1=H-B,Y0=T; auto Y=[&](double v){return Y1-(Y1-Y0)*v/ymax;}; ofstream f(path); if(!f.is_open()) return; article_svg_begin(f,W,H,"Figure 1. Localization accuracy by method"); article_axes(f,W,H,L,T,Rm,B,"Method","Penalized MAE, deg",0,ymax); double gw=(X1-X0)/max(1.0,(double)methods.size()), bw=gw*0.22; for(size_t i=0;i<methods.size();++i){ double gx=X0+i*gw; for(int j=0;j<2;j++){ int n=(j==0?1:multi_nsrc); string c=(j==0?"#3F6FA3":"#8B2E33"); auto p=article_mean_std(R,methods[i],n,"pmae"); if(!isfinite(p.first)) continue; double x=gx+gw*(j==0?0.22:0.56), y=Y(p.first), h=Y1-y; f<<"<rect x='"<<x<<"' y='"<<y<<"' width='"<<bw<<"' height='"<<h<<"' fill='"<<c<<"' stroke='black' stroke-width='0.5'/>\n";} double tx=gx+gw*0.5; f<<"<text x='"<<tx<<"' y='"<<H-B+70<<"' font-size='11' text-anchor='end' transform='rotate(-35 "<<tx<<" "<<H-B+70<<")'>"<<article_pretty_method_name(methods[i])<<"</text>\n";} vector<string> leg={"gcc_phat","mlp_raw"}; f<<"<rect x='"<<W-260<<"' y='"<<T+10<<"' width='230' height='50' fill='white' stroke='gray'/>\n"; f<<"<rect x='"<<W-248<<"' y='"<<T+24<<"' width='18' height='12' fill='#3F6FA3'/><text x='"<<W-222<<"' y='"<<T+35<<"' font-size='12'>1 source</text>\n"; f<<"<rect x='"<<W-248<<"' y='"<<T+42<<"' width='18' height='12' fill='#8B2E33'/><text x='"<<W-222<<"' y='"<<T+53<<"' font-size='12'>Multi-source</text>\n"; f<<"</svg>\n"; }
static void article_plot_fig2_f1_multi(const vector<ExpResult>& R,int multi_nsrc,const string& path="Fig3.svg"){ auto m=article_methods(R,{"gcc_phat","srp_phat_multipeak","mlp_raw","mlp_tanh","pinn_geom","pinn_phase"}); article_plot_bar_metric(R,multi_nsrc,m,"f1","Figure 2. Multi-source detection quality by method","F1-score",path); }
static void article_plot_fig3_runtime_multi(const vector<ExpResult>& R,int multi_nsrc,const string& path="Fig6.svg"){ auto m=article_methods(R,{"gcc_phat","srp_phat_multipeak","mlp_raw","mlp_tanh","pinn_geom","pinn_phase"}); article_plot_bar_metric(R,multi_nsrc,m,"inference_ms","Figure 3. Inference runtime by method","Inference time, ms/sample",path); }
static void article_plot_fig4_mae_vs_runtime(const vector<ExpResult>& R,int multi_nsrc,const string& path="Fig7.svg"){
    auto methods=article_methods(R,{"gcc_phat","srp_phat_multipeak","mlp_raw","mlp_tanh","pinn_geom","pinn_phase"}); vector<pair<string,pair<double,double>>> pts; double xmin=1e9,xmax=-1e9,ymin=1e9,ymax=-1e9; for(auto&m:methods){auto x=article_mean_std(R,m,multi_nsrc,"inference_ms"); auto y=article_mean_std(R,m,multi_nsrc,"pmae"); if(!isfinite(x.first)||!isfinite(y.first)) continue; pts.push_back({m,{x.first,y.first}}); xmin=min(xmin,x.first); xmax=max(xmax,x.first); ymin=min(ymin,y.first); ymax=max(ymax,y.first);} if(pts.empty()) return; if(!(xmax>xmin)){xmax=xmin+1;} if(!(ymax>ymin)){ymax=ymin+1;} double xp=(xmax-xmin)*0.15+1e-9, yp=(ymax-ymin)*0.15+1e-9; xmin=max(0.0,xmin-xp); xmax+=xp; ymin=max(0.0,ymin-yp); ymax+=yp; const int W=1200,H=700,L=90,T=70,Rm=280,B=90; double X0=L,X1=W-Rm,Y0=T,Y1=H-B; auto X=[&](double v){return X0+(X1-X0)*(v-xmin)/(xmax-xmin);}; auto Y=[&](double v){return Y1-(Y1-Y0)*(v-ymin)/(ymax-ymin);}; ofstream f(path); if(!f.is_open()) return; article_svg_begin(f,W,H,"Figure 4. Accuracy-speed trade-off"); article_axes(f,W,H,L,T,Rm,B,"Inference time, ms/sample","Penalized MAE, deg",ymin,ymax); for(int i=0;i<=5;i++){ double v=xmin+(xmax-xmin)*i/5.0, xx=X(v); f<<"<line x1='"<<xx<<"' y1='"<<Y1<<"' x2='"<<xx<<"' y2='"<<Y1+5<<"' stroke='black'/>\n"; f<<"<text x='"<<xx<<"' y='"<<Y1+20<<"' font-size='11' text-anchor='middle'>"<<fmt(v,3)<<"</text>\n";} for(auto&p:pts){ string c=article_color_for_method(p.first); f<<"<circle cx='"<<X(p.second.first)<<"' cy='"<<Y(p.second.second)<<"' r='6' fill='"<<c<<"' stroke='black'/>\n"; f<<"<text x='"<<X(p.second.first)+8<<"' y='"<<Y(p.second.second)-8<<"' font-size='11'>"<<article_pretty_method_name(p.first)<<"</text>\n";} article_legend(f,methods,W-260,T+10); f<<"</svg>\n"; }
static void article_plot_fig5_mae_vs_snr(const vector<ExpResult>& R,int nsrc_target,const string& path="Fig2.svg"){
    auto methods=article_methods(R,{"gcc","mlp_mh","pinn_geom","pinn_phase","gcc_phat","srp_phat_multipeak","mlp_tanh"}); map<string,vector<pair<double,double>>> C; double xmin=1e9,xmax=-1e9,ymin=1e9,ymax=-1e9; for(auto&r:R) if(r.nsrc==nsrc_target){C[r.name].push_back({r.snr_db,r.mae_deg}); xmin=min(xmin,r.snr_db);xmax=max(xmax,r.snr_db);ymin=min(ymin,r.mae_deg);ymax=max(ymax,r.mae_deg);} if(C.empty()) return; if(!(xmax>xmin)){xmin-=1;xmax+=1;} if(!(ymax>ymin)){ymin=max(0.0,ymin-1);ymax+=1;} ymin=max(0.0,ymin*0.9);ymax*=1.1; const int W=1200,H=700,L=90,T=70,Rm=280,B=90; double X0=L,X1=W-Rm,Y0=T,Y1=H-B; auto X=[&](double v){return X0+(X1-X0)*(v-xmin)/(xmax-xmin);}; auto Y=[&](double v){return Y1-(Y1-Y0)*(v-ymin)/(ymax-ymin);}; ofstream f(path); if(!f.is_open()) return; article_svg_begin(f,W,H,"Figure 5. Robustness to additive noise"); article_axes(f,W,H,L,T,Rm,B,"SNR, dB","MAE, deg",ymin,ymax); vector<string> used; for(auto&m:methods){auto it=C.find(m); if(it==C.end()) continue; auto pts=it->second; sort(pts.begin(),pts.end()); string c=article_color_for_method(m); f<<"<polyline fill='none' stroke='"<<c<<"' stroke-width='2.5' points='"; for(auto&p:pts) f<<X(p.first)<<","<<Y(p.second)<<" "; f<<"'/>\n"; for(auto&p:pts) f<<"<circle cx='"<<X(p.first)<<"' cy='"<<Y(p.second)<<"' r='3.5' fill='"<<c<<"' stroke='black' stroke-width='0.4'/>\n"; used.push_back(m);} article_legend(f,used,W-260,T+10); f<<"</svg>\n"; }
static pair<double,double> article_mean_std_extra(const vector<ExpResult>& R,const vector<string>& ex,const string&m,const string&need,const string&metric){ vector<double> v; for(size_t i=0;i<R.size()&&i<ex.size();++i) if(R[i].name==m&&ex[i]==need) v.push_back(article_metric_value(R[i],metric)); if(v.empty()) return {NAN,NAN}; return {vec_mean(v),vec_std(v)}; }
static void article_plot_fig6_reverb_robustness(const vector<ExpResult>& R,const vector<string>& echo_col,const string& path="Fig4.svg"){
    vector<string> methods=article_methods(R,{"gcc_phat","srp_phat_multipeak","mlp_tanh","pinn_phase"}); map<string,vector<pair<int,double>>> C; double ymin=1e9,ymax=-1e9; for(auto&m:methods) for(int e=0;e<=3;e++){ auto p=article_mean_std_extra(R,echo_col,m,to_string(e),"mae"); if(isfinite(p.first)){C[m].push_back({e,p.first});ymin=min(ymin,p.first);ymax=max(ymax,p.first);}} if(C.empty()) return; ymin=max(0.0,ymin*0.9); ymax=max(ymax*1.1,ymin+1); const int W=1200,H=700,L=90,T=70,Rm=280,B=90; double X0=L,X1=W-Rm,Y0=T,Y1=H-B; auto X=[&](double v){return X0+(X1-X0)*v/3.0;}; auto Y=[&](double v){return Y1-(Y1-Y0)*(v-ymin)/(ymax-ymin);}; ofstream f(path); if(!f.is_open()) return; article_svg_begin(f,W,H,"Figure 6. Reverberation robustness"); article_axes(f,W,H,L,T,Rm,B,"Number of synthetic echoes","MAE, deg",ymin,ymax); vector<string> used; for(auto&m:methods){auto it=C.find(m); if(it==C.end()) continue; string c=article_color_for_method(m); f<<"<polyline fill='none' stroke='"<<c<<"' stroke-width='2.5' points='"; for(auto&p:it->second) f<<X(p.first)<<","<<Y(p.second)<<" "; f<<"'/>\n"; for(auto&p:it->second) f<<"<circle cx='"<<X(p.first)<<"' cy='"<<Y(p.second)<<"' r='3.5' fill='"<<c<<"' stroke='black' stroke-width='0.4'/>\n"; used.push_back(m);} article_legend(f,used,W-260,T+10); f<<"</svg>\n"; }
static void article_plot_fig7_ablation_components(const vector<ExpResult>& R,int multi_nsrc,const string& path="Fig5.svg"){ vector<string> m={"mlp_raw","mlp_tanh","pinn_geom","pinn_phase"}; article_plot_bar_metric(R,multi_nsrc,m,"pmae","Ablation of the proposed components","Penalized MAE, deg",path); }

static void write_article_summary_csv(const vector<ExpResult>& R, const string& path,
                                      const string& extra_header="", const vector<string>& extra_values={}){
    struct Acc { vector<const ExpResult*> rows; string extra; };
    map<string, Acc> G;
    for(size_t i=0;i<R.size();++i){
        string extra = (i<extra_values.size()?extra_values[i]:"");
        std::ostringstream key;
        key << R[i].name << "|" << R[i].nsrc << "|" << R[i].snr_db << "|" << R[i].phys_mode
            << "|" << R[i].w_phys << "|" << R[i].w_phase << "|" << extra;
        G[key.str()].rows.push_back(&R[i]);
        G[key.str()].extra = extra;
    }

    ofstream f(path);
    f << std::setprecision(17);
    f << "method,nsrc,snr_db,phys_mode,w_phys,w_phase,repeats"
      << ",mae_mean,mae_std,pmae_mean,pmae_std,f1_mean,f1_std,precision_mean,precision_std,recall_mean,recall_std"
      << ",f1_5_mean,f1_5_std,f1_10_mean,f1_10_std,f1_30_mean,f1_30_std,pmae5_mean,pmae10_mean,pmae30_mean"
      << ",train_time_mean,train_time_std,val_time_mean,val_time_std,inference_ms_mean,inference_ms_std"
      << ",val_samples_per_sec_mean,val_samples_per_sec_std,train_ms_per_sample_epoch_mean,train_ms_per_sample_epoch_std"
      << ",gen_train_time_mean,gen_train_time_std,gen_val_time_mean,gen_val_time_std,total_runtime_incl_generation_mean,total_runtime_incl_generation_std";
    if(!extra_header.empty()) f << "," << extra_header;
    f << "\n";

    for(const auto& kv:G){
        const auto& rows=kv.second.rows;
        if(rows.empty()) continue;
        vector<double> mae,pmae,f1v,prec,rec,tt,vt,ims,vps,tmspe,gt,gv,total;
        vector<double> f15,f110,f130,pm5,pm10,pm30;
        for(const ExpResult* r: rows){
            mae.push_back(r->mae_deg);
            pmae.push_back(article_penalized_mae(*r));
            f1v.push_back(metric_f1(r->tp,r->fp,r->fn));
            f15.push_back(metric_f1(r->tp5,r->fp5,r->fn5));
            f110.push_back(metric_f1(r->tp10,r->fp10,r->fn10));
            f130.push_back(metric_f1(r->tp30,r->fp30,r->fn30));
            { long g=(long)r->tp5+r->fn5;  pm5.push_back( g>0?(r->mae_tp5*r->tp5+90.0*r->fn5)/g:0.0 ); }
            { long g=(long)r->tp10+r->fn10; pm10.push_back(g>0?(r->mae_tp10*r->tp10+90.0*r->fn10)/g:0.0); }
            { long g=(long)r->tp30+r->fn30; pm30.push_back(g>0?(r->mae_tp30*r->tp30+90.0*r->fn30)/g:0.0); }
            prec.push_back(metric_precision(r->tp,r->fp));
            rec.push_back(metric_recall(r->tp,r->fn));
            tt.push_back(r->train_time);
            vt.push_back(r->val_time);
            ims.push_back(r->inference_ms_per_sample);
            vps.push_back(r->validation_samples_per_sec);
            tmspe.push_back(r->train_ms_per_sample_epoch);
            gt.push_back(r->gen_train_time);
            gv.push_back(r->gen_val_time);
            total.push_back(r->gen_train_time + r->gen_val_time + r->train_time + r->val_time);
        }
        const ExpResult& r0=*rows.front();
        f << r0.name << "," << r0.nsrc << "," << r0.snr_db << "," << r0.phys_mode << ","
          << r0.w_phys << "," << r0.w_phase << "," << rows.size() << ","
          << vec_mean(mae) << "," << vec_std(mae) << ","
          << vec_mean(pmae) << "," << vec_std(pmae) << ","
          << vec_mean(f1v) << "," << vec_std(f1v) << ","
          << vec_mean(prec) << "," << vec_std(prec) << ","
          << vec_mean(rec) << "," << vec_std(rec) << ","
          << vec_mean(f15) << "," << vec_std(f15) << ","
          << vec_mean(f110) << "," << vec_std(f110) << ","
          << vec_mean(f130) << "," << vec_std(f130) << ","
          << vec_mean(pm5) << "," << vec_mean(pm10) << "," << vec_mean(pm30) << ","
          << vec_mean(tt) << "," << vec_std(tt) << ","
          << vec_mean(vt) << "," << vec_std(vt) << ","
          << vec_mean(ims) << "," << vec_std(ims) << ","
          << vec_mean(vps) << "," << vec_std(vps) << ","
          << vec_mean(tmspe) << "," << vec_std(tmspe) << ","
          << vec_mean(gt) << "," << vec_std(gt) << ","
          << vec_mean(gv) << "," << vec_std(gv) << ","
          << vec_mean(total) << "," << vec_std(total);
        if(!extra_header.empty()) f << "," << kv.second.extra;
        f << "\n";
    }
}

// ---------------------------------------------------------------------------
// Resume support: reload a previously written *_raw.csv so that an interrupted
// experiment can continue where it stopped. Every experiment writes its CSV
// after each completed run, so killing the process at any point is safe:
// re-launch the same command with --resume and finished runs are skipped.
static bool article_load_raw_csv(const string& path, vector<ExpResult>& R, vector<string>& tags,
                                 const string& extra_header){
    ifstream f(path);
    if(!f.is_open()) return false;
    string line;
    if(!getline(f, line)) return false;              // header
    vector<string> hdr; { string cur; for(char c: line){ if(c==','){hdr.push_back(cur);cur.clear();} else cur.push_back(c);} hdr.push_back(cur); }
    // Map column name -> index, so the parser is robust to added/reordered columns.
    std::unordered_map<string,int> col;
    for(size_t i=0;i<hdr.size();++i) col[hdr[i]]=(int)i;
    int extra_idx = -1;
    if(!extra_header.empty() && col.count(extra_header)) extra_idx = col[extra_header];

    int loaded = 0;
    while(getline(f, line)){
        if(line.empty()) continue;
        vector<string> c; { string cur; for(char ch: line){ if(ch==','){c.push_back(cur);cur.clear();} else cur.push_back(ch);} c.push_back(cur); }
        if(c.size() < 12) continue;
        auto S=[&](const char* k)->string{ auto it=col.find(k); return (it!=col.end() && it->second<(int)c.size())? c[it->second] : string(); };
        auto D=[&](const char* k)->double{ string v=S(k); return v.empty()?0.0:atof(v.c_str()); };
        auto I=[&](const char* k)->int{ string v=S(k); return v.empty()?0:atoi(v.c_str()); };
        ExpResult r;
        r.name       = S("method");
        r.repeat     = I("repeat");
        r.nsrc       = I("nsrc");
        r.snr_db     = D("snr_db");
        r.train_snr_db = col.count("train_snr_db")? D("train_snr_db") : r.snr_db;
        r.val_snr_db   = col.count("val_snr_db")? D("val_snr_db") : r.snr_db;
        r.phys_mode  = S("phys_mode");
        r.w_phys     = D("w_phys");
        r.w_phase    = D("w_phase");
        r.mae_deg    = D("mae_deg");
        r.tp         = I("tp");
        r.fp         = I("fp");
        r.fn         = I("fn");
        r.pmae_tp    = D("pmae_tp");
        r.tp5=I("tp5"); r.fp5=I("fp5"); r.fn5=I("fn5"); r.mae_tp5=D("mae_tp5");
        r.tp10=I("tp10"); r.fp10=I("fp10"); r.fn10=I("fn10"); r.mae_tp10=D("mae_tp10");
        r.tp30=I("tp30"); r.fp30=I("fp30"); r.fn30=I("fn30"); r.mae_tp30=D("mae_tp30");
        r.gen_train_time = D("gen_train_time");
        r.gen_val_time   = D("gen_val_time");
        r.train_time     = D("train_time");
        r.val_time       = D("val_time");
        r.train_samples  = I("train_samples");
        r.val_samples    = I("val_samples");
        r.inference_ms_per_sample     = D("inference_ms_per_sample");
        r.validation_samples_per_sec  = D("validation_samples_per_sec");
        r.train_ms_per_sample_epoch   = D("train_ms_per_sample_epoch");
        R.push_back(r);
        tags.push_back((extra_idx>=0 && extra_idx<(int)c.size()) ? c[extra_idx] : "");
        loaded++;
    }
    cerr << "[RESUME] loaded " << loaded << " completed run(s) from " << path << "\n";
    return loaded > 0;
}

// True if this exact run (method / nsrc / snr / repeat / extra-tag) is already present.
static bool article_already_done(const vector<ExpResult>& R, const vector<string>& tags,
                                 const string& name, int nsrc, double snr, int rep,
                                 const string& tag){
    for(size_t i=0;i<R.size();++i){
        if(R[i].name==name && R[i].nsrc==nsrc && R[i].repeat==rep &&
           fabs(R[i].snr_db-snr) < 1e-9 &&
           (tag.empty() || (i<tags.size() && tags[i]==tag)))
            return true;
    }
    return false;
}


// ---------------------------------------------------------------------------
// Epoch sweep: checks whether the "physical terms do not help" conclusion is an
// artefact of under-training. Trains the three learned variants for several
// epoch budgets and reports MAE / penalized MAE / F1 for each.
static void run_article_epochs_sweep(Args A){
    cerr << "[ARTICLE_EPOCHS] epoch sweep (checks for under-training)...\n";
    const int Rrep = max(1, A.repeats);
    const double wphys  = (A.w_phys  > 0 ? A.w_phys  : 0.05);
    const double wphase = (A.w_phase > 0 ? A.w_phase : 0.02);

    vector<int> ep_list;
    {
        string s = A.epochs_list; string cur;
        for(char ch : s){
            if(ch==',' || ch==';' || ch==' '){ if(!cur.empty()){ ep_list.push_back(atoi(cur.c_str())); cur.clear(); } }
            else cur.push_back(ch);
        }
        if(!cur.empty()) ep_list.push_back(atoi(cur.c_str()));
    }
    if(ep_list.empty()) ep_list = {5,10,15,25,40};
    cerr << "[ARTICLE_EPOCHS] budgets:";
    for(int e : ep_list) cerr << " " << e;
    cerr << "  repeats=" << Rrep << "\n";

    vector<ArticleCfg> cfgs = {
        {"mlp_tanh",   false, PhysMode::Off,   0.0,   0.0,    1, false},
        {"pinn_geom",  false, PhysMode::Geom,  wphys, 0.0,    1, false},
        {"pinn_phase", false, PhysMode::Phase, 0.0,   wphase, 1, false}
    };

    vector<ExpResult> R; vector<string> tags;
    if(A.resume) article_load_raw_csv("article_epochs_raw.csv", R, tags, "epochs");
    const int nsrc = max(2, A.slots);
    for(int ep : ep_list){
        Args Ae = A;
        Ae.epochs = ep;
        for(const auto& c : cfgs){
            for(int rep=0; rep<Rrep; ++rep){
                if(A.resume && article_already_done(R,tags,c.name,nsrc,A.snr,rep,to_string(ep))){
                    cerr << "[RESUME] skip epochs=" << ep << " " << c.name << " rep=" << rep << "\n";
                    continue;
                }
                R.push_back(run_article_cfg_once(Ae, c, nsrc, A.snr, rep, "epochs",
                                                 1.0, 1.0, 0, 0, nsrc, nsrc, nsrc));
                tags.push_back(to_string(ep));
                write_article_extra_csv(R, "article_epochs_raw.csv", "epochs", tags);
                write_article_summary_csv(R, "article_epochs_summary.csv", "epochs", tags);
                cerr << "[ARTICLE_EPOCHS] epochs=" << ep << " method=" << c.name
                     << " rep=" << rep << " mae=" << R.back().mae_deg
                     << " pmae=" << article_penalized_mae(R.back())
                     << " f1=" << metric_f1(R.back().tp,R.back().fp,R.back().fn) << "\n";
            }
        }
    }
    write_article_extra_csv(R, "article_epochs_raw.csv", "epochs", tags);
    write_article_summary_csv(R, "article_epochs_summary.csv", "epochs", tags);
    cerr << "[ARTICLE_EPOCHS] -> article_epochs_raw.csv, article_epochs_summary.csv\n";
}


// ---------------------------------------------------------------------------
// w_phys sweep: finds the range in which the geometric tau-term actually
// influences training. With the sample-scaled tau this is a meaningful
// hyper-parameter; the sweep reports MAE / penalized MAE / F1 per weight so
// that "the geometric term does not help" can be claimed only after the term
// has demonstrably been active.
static void run_article_wphys_sweep(Args A){
    cerr << "[ARTICLE_WPHYS] geometric-term weight sweep...\n";
    const int Rrep = max(1, A.repeats);
    vector<double> w_list;
    {
        string cur;
        for(char ch : A.wphys_list){
            if(ch==',' || ch==';' || ch==' '){ if(!cur.empty()){ w_list.push_back(atof(cur.c_str())); cur.clear(); } }
            else cur.push_back(ch);
        }
        if(!cur.empty()) w_list.push_back(atof(cur.c_str()));
    }
    if(w_list.empty()) w_list = {0.0,0.001,0.01,0.1,1.0};
    cerr << "[ARTICLE_WPHYS] weights:";
    for(double w : w_list) cerr << " " << w;
    cerr << "  repeats=" << Rrep << "\n";

    vector<ExpResult> R; vector<string> tags;
    if(A.resume) article_load_raw_csv("article_wphys_raw.csv", R, tags, "w_phys_value");
    const int nsrc = max(2, A.slots);
    for(double w : w_list){
        // w_phys = 0 reduces to the plain normalized MLP (no geometric term).
        ArticleCfg c = {"pinn_geom", false, (w>0.0? PhysMode::Geom : PhysMode::Off), w, 0.0, 1, false};
        std::ostringstream wt; wt << w;
        for(int rep=0; rep<Rrep; ++rep){
            if(A.resume && article_already_done(R,tags,c.name,nsrc,A.snr,rep,wt.str())){
                cerr << "[RESUME] skip w_phys=" << w << " rep=" << rep << "\n";
                continue;
            }
            R.push_back(run_article_cfg_once(A, c, nsrc, A.snr, rep, "wphys",
                                             1.0, 1.0, 0, 0, nsrc, nsrc, nsrc));
            tags.push_back(wt.str());
            write_article_extra_csv(R, "article_wphys_raw.csv", "w_phys_value", tags);
            write_article_summary_csv(R, "article_wphys_summary.csv", "w_phys_value", tags);
            cerr << "[ARTICLE_WPHYS] w_phys=" << w << " rep=" << rep
                 << " mae=" << R.back().mae_deg
                 << " pmae=" << article_penalized_mae(R.back())
                 << " f1=" << metric_f1(R.back().tp,R.back().fp,R.back().fn) << "\n";
        }
    }
    write_article_extra_csv(R, "article_wphys_raw.csv", "w_phys_value", tags);
    write_article_summary_csv(R, "article_wphys_summary.csv", "w_phys_value", tags);
    cerr << "[ARTICLE_WPHYS] -> article_wphys_raw.csv, article_wphys_summary.csv\n";
}

static void run_article_wphase_sweep(Args A){
    cerr << "[ARTICLE_WPHASE] phase-term weight sweep...\n";
    const int Rrep = max(1, A.repeats);
    vector<double> w_list;
    {
        string cur;
        for(char ch : A.wphase_list){
            if(ch==',' || ch==';' || ch==' '){ if(!cur.empty()){ w_list.push_back(atof(cur.c_str())); cur.clear(); } }
            else cur.push_back(ch);
        }
        if(!cur.empty()) w_list.push_back(atof(cur.c_str()));
    }
    if(w_list.empty()) w_list = {0.0,0.001,0.01,0.1,1.0};
    cerr << "[ARTICLE_WPHASE] weights:";
    for(double w : w_list) cerr << " " << w;
    cerr << "  repeats=" << Rrep << "\n";

    vector<ExpResult> R; vector<string> tags;
    if(A.resume) article_load_raw_csv("article_wphase_raw.csv", R, tags, "w_phase_value");
    const int nsrc = max(2, A.slots);
    for(double w : w_list){
        // w_phase = 0 reduces to the plain normalized MLP (no phase term).
        ArticleCfg c = {"pinn_phase", false, (w>0.0? PhysMode::Phase : PhysMode::Off), 0.0, w, 1, false};
        std::ostringstream wt; wt << w;
        for(int rep=0; rep<Rrep; ++rep){
            if(A.resume && article_already_done(R,tags,c.name,nsrc,A.snr,rep,wt.str())){
                cerr << "[RESUME] skip w_phase=" << w << " rep=" << rep << "\n";
                continue;
            }
            R.push_back(run_article_cfg_once(A, c, nsrc, A.snr, rep, "wphase",
                                             1.0, 1.0, 0, 0, nsrc, nsrc, nsrc));
            tags.push_back(wt.str());
            write_article_extra_csv(R, "article_wphase_raw.csv", "w_phase_value", tags);
            write_article_summary_csv(R, "article_wphase_summary.csv", "w_phase_value", tags);
            cerr << "[ARTICLE_WPHASE] w_phase=" << w << " rep=" << rep
                 << " mae=" << R.back().mae_deg
                 << " pmae=" << article_penalized_mae(R.back())
                 << " f1=" << metric_f1(R.back().tp,R.back().fp,R.back().fn) << "\n";
        }
    }
    write_article_extra_csv(R, "article_wphase_raw.csv", "w_phase_value", tags);
    write_article_summary_csv(R, "article_wphase_summary.csv", "w_phase_value", tags);
    cerr << "[ARTICLE_WPHASE] -> article_wphase_raw.csv, article_wphase_summary.csv\n";
}


// ============================================================================
// Paper A: physics-informed CNN on SRP-PHAT maps.
// Trains SrpCNN to refine the SRP map into a source heatmap; evaluates peaks
// with the same honest optimal-matching protocol as the other methods.
// ============================================================================
static void run_article_cnn(Args A){
    cerr << "[ARTICLE_CNN] physics-informed CNN on SRP-PHAT maps\n";
    const int Rrep = std::max(1, A.repeats);
    const int nsrc = std::max(2, A.slots);
    const int G = A.cnn_grid;
    const double sigma_bins = A.cnn_sigma;    // heatmap bump width (bins)
    const int tol_levels[3] = {5,10,30};

    MicGeom geom = MicGeom::equilateral(A.d);
    FeatConf F; F.fs=A.fs; F.nfft=A.nfft; F.fmax=A.fmax; F.hop=A.nfft/2;
    SynthConf S; S.fs=A.fs; S.nsamp=A.nfft; S.c=343.0; S.f0=A.f0; S.snr_db=A.snr;
    S.use_rir=A.use_rir; S.rir_rt60=A.rir_rt60; S.rir_order=A.rir_order; S.src_dist=A.src_dist;

    ofstream fcsv("article_cnn_summary.csv");
    fcsv << std::setprecision(9);
    fcsv << "method,nsrc,snr_db,repeat,f1_5,f1_10,f1_30,recall,mae_deg\n";

    for(int rep=0; rep<Rrep; ++rep){
        std::uint64_t seed = (std::uint64_t)A.seed + 900001ull*(rep+1);
        RNG rng_tr(seed ^ 0x1111u), rng_va(seed ^ 0x2222u);
        A.nsrc_max = nsrc;
        // Legacy command now also uses exact-N examples to avoid the historical
        // 1..N mixture bug. For publication-quality validation, prefer
        // --article_cnn_fair, which adds a held-out test set and threshold tuning.
        Dataset Dtr = make_dataset_exact_sources((size_t)A.train, geom, S, F, rng_tr, nsrc);
        Dataset Dva = make_dataset_exact_sources((size_t)A.val,   geom, S, F, rng_va, nsrc);

        // Precompute SRP maps + target heatmaps
        std::vector<std::vector<float>> Xtr(Dtr.items.size()), Ttr(Dtr.items.size()), Ctr(Dtr.items.size());
        for(size_t i=0;i<Dtr.items.size();++i){
            Xtr[i]=build_srp_map(Dtr.items[i], geom, F, S, G);
            Ttr[i]=srp_target_heatmap(Dtr.items[i].u_gt, G, sigma_bins);
            if(A.cnn_phys) Ctr[i]=build_geom_consistency_map(Dtr.items[i], geom, F, S, G);
        }
        SrpCNN net(G, A.cnn_channels, A.cnn_ksize, seed);

        // Train
        std::vector<size_t> order(Dtr.items.size()); for(size_t i=0;i<order.size();++i) order[i]=i;
        for(int e=0;e<A.epochs;++e){
            for(size_t j=order.size();j>1;--j){ size_t k=(size_t)(rng_tr.uni()*j); std::swap(order[j-1],order[k]); }
            double Lsum=0;
            for(size_t oi=0; oi<order.size(); ++oi){
                size_t i=order[oi];
                // physics-informed regularizer gradient on the heatmap (optional)
                std::vector<float>* dExtra=nullptr; std::vector<float> dphys;
                if(A.cnn_phys){
                    // Genuine geometry-consistency regularizer: penalize heatmap mass
                    // at azimuths where the three microphone pairs DISAGREE (low
                    // consistency), i.e. phantom peaks of the SRP sum. The penalty on
                    // out[g] is proportional to positive output times the inconsistency
                    // (1 - C[g]); its gradient pushes mass off physically inconsistent
                    // directions, which the plain MSE-to-heatmap target does not do.
                    dphys.assign(G,0.0f);
                    std::vector<float> hid,out; net.forward(Xtr[i],hid,out);
                    for(int g=0;g<G;++g){
                        float incons = 1.0f - Ctr[i][g];      // high where pairs disagree
                        float pos = out[g]>0.0f? out[g] : 0.0f;
                        dphys[g] = A.w_phys * incons * pos;    // d/dout of 0.5*w*incons*out^2
                    }
                    dExtra=&dphys;
                }
                Lsum += net.train_step(Xtr[i], Ttr[i], (float)A.lr, dExtra);
            }
            if(e==A.epochs-1) cerr << "[ARTICLE_CNN] rep="<<rep<<" final_epoch_loss="<<Lsum/std::max<size_t>(1,order.size())<<"\n";
        }

        // Evaluate
        long tp[3]={0,0,0}, fp[3]={0,0,0}, fn[3]={0,0,0};
        double mae_sum=0; long mae_cnt=0; long gt_total=0, tp5_total=0;
        for(size_t i=0;i<Dva.items.size();++i){
            auto x=build_srp_map(Dva.items[i], geom, F, S, G);
            std::vector<float> hid,out; net.forward(x,hid,out);
            auto preds = srp_heatmap_peaks(out, nsrc, A.cnn_rel_thr, A.min_sep_deg);
            const auto& gt = Dva.items[i].u_gt;
            gt_total += (long)gt.size();
            // unthresholded matched MAE
            auto amatch = optimal_angle_matches(preds, gt, 180.0);
            for(auto&m:amatch){ mae_sum+=m.angle_deg; mae_cnt++; }
            for(int L=0;L<3;++L){
                auto mm=optimal_angle_matches(preds, gt, (double)tol_levels[L]);
                int t=(int)mm.size();
                tp[L]+=t; fp[L]+=std::max(0,(int)preds.size()-t); fn[L]+=std::max(0,(int)gt.size()-t);
                if(L==0) tp5_total+=t;
            }
        }
        auto f1=[&](int L){ double p=tp[L]+fp[L]>0?(double)tp[L]/(tp[L]+fp[L]):0.0;
                            double r=tp[L]+fn[L]>0?(double)tp[L]/(tp[L]+fn[L]):0.0;
                            return (p+r>0)?2*p*r/(p+r):0.0; };
        double recall = gt_total>0? (double)tp5_total/gt_total : 0.0;
        double mae = mae_cnt>0? mae_sum/mae_cnt : 0.0;
        string method = A.cnn_phys? "cnn_srp_pinn" : "cnn_srp";
        fcsv << method << "," << nsrc << "," << A.snr << "," << rep << ","
             << f1(0) << "," << f1(1) << "," << f1(2) << "," << recall << "," << mae << "\n";
        fcsv.flush();
        cerr << "[ARTICLE_CNN] rep="<<rep<<" F1@5="<<f1(0)<<" F1@30="<<f1(2)<<" recall="<<recall<<" MAE="<<mae<<"\n";
    }
    cerr << "[ARTICLE_CNN] -> article_cnn_summary.csv\n";
}


// ============================================================================
// Fair paper protocol for the SRP-map CNN.
//
// Key safeguards:
//   * every sample contains exactly --nsrc_exact sources;
//   * train, validation, and test sets use disjoint deterministic seeds;
//   * SRP and CNN use the same SRP map, grid, peak picker, maximum peak count,
//     and minimum peak separation;
//   * each method selects its relative peak threshold on validation data only;
//   * the selected threshold is evaluated once on the held-out test set;
//   * matched MAE is reported together with precision/recall/F1, FN-penalized
//     MAE, and source-count error so missed sources cannot be hidden by MAE.
// ============================================================================
struct FairMetrics {
    long tp5=0, fp5=0, fn5=0;
    long tp10=0, fp10=0, fn10=0;
    long tp30=0, fp30=0, fn30=0;
    long gt_total=0, pred_total=0;
    double matched_err_sum=0.0; long matched_err_count=0;
    double tp5_err_sum=0.0;
    double source_count_abs_sum=0.0;
    double frontend_ms_per_sample=0.0;
    double post_ms_per_sample=0.0;
};

static double fair_precision(long tp,long fp){ return (tp+fp)>0 ? (double)tp/(double)(tp+fp) : 0.0; }
static double fair_recall(long tp,long fn){ return (tp+fn)>0 ? (double)tp/(double)(tp+fn) : 0.0; }
static double fair_f1(long tp,long fp,long fn){
    double p=fair_precision(tp,fp), r=fair_recall(tp,fn);
    return (p+r)>0.0 ? 2.0*p*r/(p+r) : 0.0;
}
static double fair_matched_mae(const FairMetrics& m){
    return m.matched_err_count>0 ? m.matched_err_sum/(double)m.matched_err_count : 0.0;
}
static double fair_pmae5(const FairMetrics& m){
    // False-negative-penalized MAE. False positives remain visible in precision/F1.
    return m.gt_total>0 ? (m.tp5_err_sum + 90.0*(double)m.fn5)/(double)m.gt_total : 0.0;
}
static double fair_count_mae(const FairMetrics& m, size_t n){
    return n>0 ? m.source_count_abs_sum/(double)n : 0.0;
}

static vector<double> parse_threshold_list(const string& text){
    vector<double> out; string cur;
    auto flush=[&](){
        if(cur.empty()) return;
        try { double v=stod(cur); if(v>0.0 && v<=1.0) out.push_back(v); } catch(...) {}
        cur.clear();
    };
    for(char ch:text){ if(ch==',' || ch==';' || isspace((unsigned char)ch)) flush(); else cur.push_back(ch); }
    flush();
    sort(out.begin(),out.end());
    out.erase(unique(out.begin(),out.end()),out.end());
    if(out.empty()) out={0.30,0.40,0.50,0.60};
    return out;
}

static FairMetrics evaluate_score_maps(const vector<vector<float>>& score_maps,
                                       const Dataset& D, int max_peaks,
                                       double threshold, double min_sep_deg){
    FairMetrics m;
    const size_t n=min(score_maps.size(),D.items.size());
    for(size_t i=0;i<n;++i){
        auto preds=srp_heatmap_peaks(score_maps[i],max_peaks,threshold,min_sep_deg);
        const auto& gt=D.items[i].u_gt;
        m.gt_total+=(long)gt.size(); m.pred_total+=(long)preds.size();
        m.source_count_abs_sum += fabs((double)preds.size()-(double)gt.size());

        auto allm=optimal_angle_matches(preds,gt,180.0);
        for(const auto& a:allm){ m.matched_err_sum+=a.angle_deg; m.matched_err_count++; }
        auto add_tol=[&](double tol,long&tp,long&fp,long&fn,double*errsum){
            auto mm=optimal_angle_matches(preds,gt,tol); long t=(long)mm.size();
            tp+=t; fp+=max(0,(int)preds.size()-(int)t); fn+=max(0,(int)gt.size()-(int)t);
            if(errsum) for(const auto&a:mm) *errsum+=a.angle_deg;
        };
        add_tol(5.0,m.tp5,m.fp5,m.fn5,&m.tp5_err_sum);
        add_tol(10.0,m.tp10,m.fp10,m.fn10,nullptr);
        add_tol(30.0,m.tp30,m.fp30,m.fn30,nullptr);
    }
    return m;
}


static FairMetrics evaluate_direction_lists(const vector<vector<array<double,2>>>&pred_lists,
                                             const Dataset&D){
    FairMetrics m; const size_t n=min(pred_lists.size(),D.items.size());
    for(size_t i=0;i<n;++i){
        const auto&preds=pred_lists[i]; const auto&gt=D.items[i].u_gt;
        m.gt_total+=(long)gt.size(); m.pred_total+=(long)preds.size();
        m.source_count_abs_sum+=fabs((double)preds.size()-(double)gt.size());
        auto allm=optimal_angle_matches(preds,gt,180.0);
        for(const auto&a:allm){m.matched_err_sum+=a.angle_deg;m.matched_err_count++;}
        auto add=[&](double tol,long&tp,long&fp,long&fn,double*err){
            auto mm=optimal_angle_matches(preds,gt,tol); long t=(long)mm.size();
            tp+=t;fp+=max(0,(int)preds.size()-(int)t);fn+=max(0,(int)gt.size()-(int)t);
            if(err)for(const auto&a:mm)*err+=a.angle_deg;
        };
        add(5.0,m.tp5,m.fp5,m.fn5,&m.tp5_err_sum);
        add(10.0,m.tp10,m.fp10,m.fn10,nullptr);
        add(30.0,m.tp30,m.fp30,m.fn30,nullptr);
    }
    return m;
}

static bool fair_better(const FairMetrics& a,double athr,const FairMetrics& b,double bthr){
    const double af=fair_f1(a.tp5,a.fp5,a.fn5), bf=fair_f1(b.tp5,b.fp5,b.fn5);
    if(fabs(af-bf)>1e-12) return af>bf;
    const double ap=fair_pmae5(a), bp=fair_pmae5(b);
    if(fabs(ap-bp)>1e-12) return ap<bp;
    const double ar=fair_recall(a.tp5,a.fn5), br=fair_recall(b.tp5,b.fn5);
    if(fabs(ar-br)>1e-12) return ar>br;
    return athr>bthr; // conservative final tie-break: fewer weak peaks
}

static void write_fair_row(ofstream& f,const string& method,const string& split,int rep,
                           int nsrc,double snr,double thr,const FairMetrics&m,size_t n,
                           double rt60,double w_phys,const string& signal_mode,
                           double room_lx,double room_ly,double room_lz,
                           double w_cs=0.0,int cs_bins=0){
    f<<method<<","<<split<<","<<rep<<","<<nsrc<<","<<snr<<","<<thr<<",";
    // experimental-condition columns (so aggregation can group correctly)
    f<<rt60<<","<<w_phys<<","<<w_cs<<","<<cs_bins<<","<<signal_mode<<","<<room_lx<<"x"<<room_ly<<"x"<<room_lz<<",";
    f<<fair_precision(m.tp5,m.fp5)<<","<<fair_recall(m.tp5,m.fn5)<<","<<fair_f1(m.tp5,m.fp5,m.fn5)<<",";
    f<<fair_f1(m.tp10,m.fp10,m.fn10)<<","<<fair_f1(m.tp30,m.fp30,m.fn30)<<",";
    f<<fair_matched_mae(m)<<","<<fair_pmae5(m)<<","<<fair_count_mae(m,n)<<",";
    f<<(n? (double)m.pred_total/(double)n:0.0)<<","<<m.frontend_ms_per_sample<<","<<m.post_ms_per_sample<<","<<(m.frontend_ms_per_sample+m.post_ms_per_sample)<<",";
    f<<m.tp5<<","<<m.fp5<<","<<m.fn5<<"\n";
}

static void run_article_cnn_fair(Args A){
    const int Rrep=max(1,A.repeats);
    const int nsrc=max(1,A.nsrc_exact);
    const int G=max(90,A.cnn_grid);
    const vector<double> thresholds=parse_threshold_list(A.fair_thresholds);
    string cnn_name;
    if(A.cnn_cross_spectral){
        cnn_name=A.cnn_phys?"cnn_srp_geometry_cross_spectral":"cnn_srp_cross_spectral";
        if(A.cs_diffuse) cnn_name+="_diffuse";
        if(A.cs_huber_delta>0.0) cnn_name+="_robust";
        if(A.cs_welch_nfft>0) cnn_name+="_welch";
    } else cnn_name=A.cnn_phys?"cnn_srp_geometry_regularized":"cnn_srp_plain";
    const string sweep_path=A.fair_prefix+"_threshold_sweep.csv";
    const string test_path=A.fair_prefix+"_test_results.csv";
    const string manifest_path=A.fair_prefix+"_dataset_manifest.csv";
    const string csdiag_path=A.fair_prefix+"_cross_spectral_diagnostics.csv";

    MicGeom geom=MicGeom::equilateral(A.d);
    FeatConf F; F.fs=A.fs; F.nfft=A.nfft; F.fmax=A.fmax; F.hop=A.nfft/2;
    SynthConf S=make_synth_conf_from_args(A);

    ofstream fsweep(sweep_path), ftest(test_path), fmanifest(manifest_path), fcs;
    if(A.cnn_cross_spectral || A.cs_rerank) fcs.open(csdiag_path);
    fsweep<<setprecision(12); ftest<<setprecision(12); fmanifest<<setprecision(12);
    if(fcs.is_open()){ fcs<<setprecision(12); fcs<<"method,split,repeat,mean_operator_residual,oracle_operator_residual,cs_bins,w_cs,cs_ridge,cs_diffuse,cs_huber_delta,cs_welch_nfft\n"; }
    const char* header="method,split,repeat,nsrc,snr_db,threshold,rt60_s,w_phys,w_cs,cs_bins,signal_mode,room,precision_5,recall_5,f1_5,f1_10,f1_30,matched_mae_deg,pmae5_deg,source_count_mae,mean_predictions,frontend_ms_per_sample,post_ms_per_sample,total_ms_per_sample,tp5,fp5,fn5\n";
    fsweep<<header; ftest<<header;
    fmanifest<<"repeat,train_seed,validation_seed,test_seed,train_count,validation_count,test_count,nsrc_exact,grid,min_sep_deg,thresholds,cnn_phys,w_phys,cnn_cross_spectral,w_cs,cs_bins,cs_peak_window,cs_temperature,cs_ridge,cs_warmup_epochs,cs_diffuse,cs_huber_delta,cs_welch_nfft,cs_hybrid_rerank,cs_gate_list\n";

    cerr<<"[FAIR] exact sources="<<nsrc<<" train/val/test="<<A.train<<"/"<<A.val<<"/"<<A.test
        <<" grid="<<G<<" min_sep="<<A.min_sep_deg<<" thresholds="<<A.fair_thresholds
        <<" cs="<<(A.cnn_cross_spectral?1:0)<<" w_cs="<<A.w_cs<<" cs_bins="<<A.cs_bins
        <<" diffuse="<<(A.cs_diffuse?1:0)<<" huber="<<A.cs_huber_delta
        <<" welch="<<A.cs_welch_nfft<<" hybrid="<<(A.cs_hybrid_rerank?1:0)<<"\n";

    for(int rep=0;rep<Rrep;++rep){
        const uint64_t base=(uint64_t)A.seed+1000003ull*(uint64_t)(rep+1);
        const uint64_t train_seed=base^0xA11CE001ull;
        const uint64_t val_seed=base^0xB22DF002ull;
        const uint64_t test_seed=base^0xC33EF003ull;
        RNG rng_tr(train_seed),rng_va(val_seed),rng_te(test_seed);
        Dataset Dtr=make_dataset_exact_sources((size_t)A.train,geom,S,F,rng_tr,nsrc);
        Dataset Dva=make_dataset_exact_sources((size_t)A.val,geom,S,F,rng_va,nsrc);
        Dataset Dte=make_dataset_exact_sources((size_t)A.test,geom,S,F,rng_te,nsrc);
        fmanifest<<rep<<","<<train_seed<<","<<val_seed<<","<<test_seed<<","<<A.train<<","<<A.val<<","<<A.test<<","<<nsrc<<","<<G<<","<<A.min_sep_deg<<",""<<A.fair_thresholds<<"","<<(A.cnn_phys?1:0)<<","<<A.w_phys<<","<<(A.cnn_cross_spectral?1:0)<<","<<A.w_cs<<","<<A.cs_bins<<","<<A.cs_peak_window<<","<<A.cs_temperature<<","<<A.cs_ridge<<","<<A.cs_warmup_epochs<<","<<(A.cs_diffuse?1:0)<<","<<A.cs_huber_delta<<","<<A.cs_welch_nfft<<","<<(A.cs_hybrid_rerank?1:0)<<",""<<A.cs_gate_list<<""\n";
        fmanifest.flush();

        vector<CrossSpectralObservation> Otr,Ova,Ote;
        if(A.cnn_cross_spectral || A.cs_rerank){
            Otr.resize(Dtr.items.size()); Ova.resize(Dva.items.size()); Ote.resize(Dte.items.size());
            for(size_t i=0;i<Dtr.items.size();++i) Otr[i]=build_cross_spectral_observation(Dtr.items[i],F,A.cs_bins,A.cs_welch_nfft,A.cs_precedence_ms);
            for(size_t i=0;i<Dva.items.size();++i) Ova[i]=build_cross_spectral_observation(Dva.items[i],F,A.cs_bins,A.cs_welch_nfft,A.cs_precedence_ms);
            for(size_t i=0;i<Dte.items.size();++i) Ote[i]=build_cross_spectral_observation(Dte.items[i],F,A.cs_bins,A.cs_welch_nfft,A.cs_precedence_ms);
        }

        vector<vector<float>> Xtr(Dtr.items.size()),Ttr(Dtr.items.size()),Ctr(Dtr.items.size());
        for(size_t i=0;i<Dtr.items.size();++i){
            Xtr[i]=build_srp_map(Dtr.items[i],geom,F,S,G);
            Ttr[i]=srp_target_heatmap(Dtr.items[i].u_gt,G,A.cnn_sigma);
            if(A.cnn_phys) Ctr[i]=build_geom_consistency_map(Dtr.items[i],geom,F,S,G);
        }
        SrpCNN net(G,A.cnn_channels,A.cnn_ksize,base^0xD44F0004ull);
        vector<size_t> order(Dtr.items.size()); iota(order.begin(),order.end(),0);
        for(int e=0;e<A.epochs;++e){
            for(size_t j=order.size();j>1;--j){ size_t k=(size_t)(rng_tr.uni()*j); swap(order[j-1],order[k]); }
            double Lsum=0.0, LcsSum=0.0;
            for(size_t oi:order){
                vector<float> extra_grad; bool have_extra=false; float extra_loss=0.0f;
                vector<float> hid,out;
                if(A.cnn_phys || (A.cnn_cross_spectral && e>=A.cs_warmup_epochs)) net.forward(Xtr[oi],hid,out);
                if(A.cnn_phys){
                    extra_grad.assign(G,0.0f); have_extra=true;
                    for(int g=0;g<G;++g){ float pos=max(0.0f,out[g]); extra_grad[g]+=(float)A.w_phys*(1.0f-Ctr[oi][g])*pos; }
                }
                if(A.cnn_cross_spectral && e>=A.cs_warmup_epochs && A.w_cs>0.0){
                    if(!have_extra){extra_grad.assign(G,0.0f);have_extra=true;}
                    auto cs=cross_spectral_operator_loss_grad(out,Otr[oi],geom,S.c,nsrc,A.cs_peak_window,
                                                              A.cs_temperature,A.cs_ridge,A.min_sep_deg,A.cs_diffuse,A.cs_huber_delta);
                    for(int g=0;g<G;++g) extra_grad[g]+=(float)A.w_cs*cs.grad[g];
                    extra_loss+=(float)(A.w_cs*cs.loss); LcsSum+=cs.loss;
                }
                Lsum+=net.train_step(Xtr[oi],Ttr[oi],(float)A.lr,have_extra?&extra_grad:nullptr,extra_loss);
            }
            cerr<<"[FAIR] rep="<<rep<<" epoch="<<(e+1)<<"/"<<A.epochs
                <<" loss="<<Lsum/max<size_t>(1,order.size());
            if(A.cnn_cross_spectral && e>=A.cs_warmup_epochs) cerr<<" cs_raw="<<LcsSum/max<size_t>(1,order.size());
            cerr<<"\n";
        }

        auto make_maps=[&](const Dataset&D,vector<vector<float>>&srp,vector<vector<float>>&cnn){
            srp.resize(D.items.size()); cnn.resize(D.items.size());
            for(size_t i=0;i<D.items.size();++i){
                srp[i]=build_srp_map(D.items[i],geom,F,S,G);
                vector<float> hid; net.forward(srp[i],hid,cnn[i]);
            }
        };
        vector<vector<float>> val_srp,val_cnn,test_srp,test_cnn;
        make_maps(Dva,val_srp,val_cnn); make_maps(Dte,test_srp,test_cnn);

        auto mean_operator_residual=[&](const vector<vector<float>>&maps,const Dataset&D,
                                        const vector<CrossSpectralObservation>&Obs){
            if(Obs.empty()) return pair<double,double>{std::nan(""),std::nan("")};
            double rp=0.0,ro=0.0; size_t n=min({maps.size(),D.items.size(),Obs.size()});
            for(size_t i=0;i<n;++i){
                auto dirs=srp_heatmap_peaks(maps[i],nsrc,0.0,A.min_sep_deg);
                while((int)dirs.size()<nsrc){auto more=top_peak_indices_fixed(maps[i],nsrc,A.min_sep_deg);dirs.clear();for(int g:more){double az=-PI+2*PI*g/(double)G;dirs.push_back({cos(az),sin(az)});}}
                rp+=cross_spectral_residual_for_dirs(Obs[i],geom,S.c,dirs,A.cs_ridge,A.cs_diffuse,A.cs_huber_delta);
                ro+=cross_spectral_residual_for_dirs(Obs[i],geom,S.c,D.items[i].u_gt,A.cs_ridge,A.cs_diffuse,A.cs_huber_delta);
            }
            return pair<double,double>{n?rp/n:std::nan(""),n?ro/n:std::nan("")};
        };

        auto select_threshold=[&](const string&name,const vector<vector<float>>&maps){
            FairMetrics best; double best_thr=thresholds.front(); bool have=false;
            for(double thr:thresholds){
                FairMetrics m=evaluate_score_maps(maps,Dva,nsrc,thr,A.min_sep_deg);
                write_fair_row(fsweep,name,"validation",rep,nsrc,A.snr,thr,m,Dva.items.size(), (A.use_rir?A.rir_rt60:0.0), (A.cnn_phys?A.w_phys:0.0), A.signal_mode, A.room_lx, A.room_ly, A.room_lz, (A.cnn_cross_spectral?A.w_cs:0.0), (A.cnn_cross_spectral?A.cs_bins:0));
                if(!have || fair_better(m,thr,best,best_thr)){ best=m; best_thr=thr; have=true; }
            }
            fsweep.flush(); return best_thr;
        };
        double srp_thr=select_threshold("srp_phat_fair",val_srp);
        double cnn_thr=select_threshold(cnn_name,val_cnn);

        auto timed_test=[&](const string&name,double thr,bool use_cnn){
            FairMetrics m=evaluate_score_maps(use_cnn?test_cnn:test_srp,Dte,nsrc,thr,A.min_sep_deg);
            Timer tf;
            vector<vector<float>> maps(Dte.items.size());
            for(size_t i=0;i<Dte.items.size();++i) maps[i]=build_srp_map(Dte.items[i],geom,F,S,G);
            m.frontend_ms_per_sample=Dte.items.empty()?0.0:tf.ms()/(double)Dte.items.size();
            Timer tp;
            for(size_t i=0;i<Dte.items.size();++i){
                if(use_cnn){ vector<float>hid,out; net.forward(maps[i],hid,out); (void)srp_heatmap_peaks(out,nsrc,thr,A.min_sep_deg); }
                else { (void)srp_heatmap_peaks(maps[i],nsrc,thr,A.min_sep_deg); }
            }
            m.post_ms_per_sample=Dte.items.empty()?0.0:tp.ms()/(double)Dte.items.size();
            write_fair_row(ftest,name,"test",rep,nsrc,A.snr,thr,m,Dte.items.size(), (A.use_rir?A.rir_rt60:0.0), (use_cnn&&A.cnn_phys?A.w_phys:0.0), A.signal_mode, A.room_lx, A.room_ly, A.room_lz, (use_cnn&&A.cnn_cross_spectral?A.w_cs:0.0), (use_cnn&&A.cnn_cross_spectral?A.cs_bins:0));
            ftest.flush();
            cerr<<"[FAIR] rep="<<rep<<" "<<name<<" thr="<<thr
                <<" F1@5="<<fair_f1(m.tp5,m.fp5,m.fn5)<<" recall="<<fair_recall(m.tp5,m.fn5)
                <<" matched_MAE="<<fair_matched_mae(m)<<" pMAE5="<<fair_pmae5(m)
                <<" total_ms="<<(m.frontend_ms_per_sample+m.post_ms_per_sample)<<"\n";
        };
        timed_test("srp_phat_fair",srp_thr,false);
        timed_test(cnn_name,cnn_thr,true);

        // Activate operator methods 1,2,4 for this run BEFORE any operator
        // residual is computed, so the diagnostics and the reranker use the
        // same fit options. (Method 3 already affected the observation build.)
        g_cs_subband_gate=A.cs_subband_gate;
        g_cs_coherence_weight=A.cs_coherence_weight;
        g_cs_n_reflect=A.cs_early_refl;

        if(fcs.is_open() && !Ote.empty()){
            auto rs=mean_operator_residual(test_srp,Dte,Ote);
            auto rc=mean_operator_residual(test_cnn,Dte,Ote);
            fcs<<"srp_phat_fair,test,"<<rep<<","<<rs.first<<","<<rs.second<<","<<A.cs_bins<<",0,"<<A.cs_ridge<<","<<(A.cs_diffuse?1:0)<<","<<A.cs_huber_delta<<","<<A.cs_welch_nfft<<"\n";
            fcs<<cnn_name<<",test,"<<rep<<","<<rc.first<<","<<rc.second<<","<<A.cs_bins<<","<<(A.cnn_cross_spectral?A.w_cs:0.0)<<","<<A.cs_ridge<<","<<(A.cs_diffuse?1:0)<<","<<A.cs_huber_delta<<","<<A.cs_welch_nfft<<"\n";
            fcs.flush();
        }
        if(A.cs_rerank && !Ote.empty()){
            string op_tag="cross_spectral";
            if(A.cs_diffuse) op_tag+="_diffuse";
            if(A.cs_huber_delta>0.0) op_tag+="_robust";
            if(A.cs_welch_nfft>0) op_tag+="_welch";
            if(A.cs_subband_gate) op_tag+="_subgate";
            if(A.cs_coherence_weight) op_tag+="_coh";
            if(A.cs_early_refl>0) op_tag+="_refl"+std::to_string(A.cs_early_refl);
            if(A.cs_precedence_ms>0.0) op_tag+="_prec";
            auto unconditional=[&](const string&name,const vector<vector<float>>&maps,
                                   const vector<CrossSpectralObservation>&Obs,const Dataset&D,
                                   bool write_test){
                vector<vector<array<double,2>>> pred(D.items.size()); Timer tr;
                for(size_t i=0;i<D.items.size();++i)
                    pred[i]=cross_spectral_rerank(maps[i],Obs[i],geom,S.c,nsrc,A.cs_candidates,
                                                   A.min_sep_deg,A.cs_ridge,A.cs_diffuse,A.cs_huber_delta);
                FairMetrics m=evaluate_direction_lists(pred,D);
                m.frontend_ms_per_sample=std::nan("");
                m.post_ms_per_sample=D.items.empty()?0.0:tr.ms()/(double)D.items.size();
                if(write_test){
                    write_fair_row(ftest,name,"test",rep,nsrc,A.snr,0.0,m,D.items.size(),
                                   (A.use_rir?A.rir_rt60:0.0),0.0,A.signal_mode,
                                   A.room_lx,A.room_ly,A.room_lz);
                    ftest.flush();
                    cerr<<"[FAIR] rep="<<rep<<" "<<name<<" F1@5="<<fair_f1(m.tp5,m.fp5,m.fn5)
                        <<" matched_MAE="<<fair_matched_mae(m)<<" pMAE5="<<fair_pmae5(m)<<"\n";
                }
                return m;
            };
            unconditional("srp_"+op_tag+"_rerank",test_srp,Ote,Dte,true);
            unconditional(cnn_name+"_"+op_tag+"_rerank",test_cnn,Ote,Dte,true);

            if(A.cs_hybrid_rerank){
                vector<double> gates=parse_threshold_list(A.cs_gate_list);
                auto hybrid_one=[&](const string&name,const vector<vector<float>>&valmaps,
                                    const vector<vector<float>>&testmaps,double fallback_thr){
                    vector<CrossSpectralRerankResult> valrr(Dva.items.size());
                    vector<vector<array<double,2>>> valbase(Dva.items.size());
                    for(size_t i=0;i<Dva.items.size();++i){
                        valrr[i]=cross_spectral_rerank_result(valmaps[i],Ova[i],geom,S.c,nsrc,
                                   A.cs_candidates,A.min_sep_deg,A.cs_ridge,A.cs_diffuse,A.cs_huber_delta);
                        valbase[i]=srp_heatmap_peaks(valmaps[i],nsrc,fallback_thr,A.min_sep_deg);
                    }
                    FairMetrics best; double best_gate=gates.front(); bool have=false;
                    for(double gate:gates){
                        vector<vector<array<double,2>>> pred(Dva.items.size());
                        for(size_t i=0;i<Dva.items.size();++i)
                            pred[i]=(valrr[i].mismatch<=gate)?valrr[i].dirs:valbase[i];
                        FairMetrics m=evaluate_direction_lists(pred,Dva);
                        if(!have || fair_better(m,gate,best,best_gate)){
                            best=m; best_gate=gate; have=true;
                        }
                    }
                    vector<CrossSpectralRerankResult> testrr(Dte.items.size());
                    vector<vector<array<double,2>>> testbase(Dte.items.size()),pred(Dte.items.size());
                    Timer tr;
                    for(size_t i=0;i<Dte.items.size();++i){
                        testrr[i]=cross_spectral_rerank_result(testmaps[i],Ote[i],geom,S.c,nsrc,
                                  A.cs_candidates,A.min_sep_deg,A.cs_ridge,A.cs_diffuse,A.cs_huber_delta);
                        testbase[i]=srp_heatmap_peaks(testmaps[i],nsrc,fallback_thr,A.min_sep_deg);
                        pred[i]=(testrr[i].mismatch<=best_gate)?testrr[i].dirs:testbase[i];
                    }
                    FairMetrics m=evaluate_direction_lists(pred,Dte);
                    m.frontend_ms_per_sample=std::nan("");
                    m.post_ms_per_sample=Dte.items.empty()?0.0:tr.ms()/(double)Dte.items.size();
                    write_fair_row(ftest,name,"test",rep,nsrc,A.snr,best_gate,m,Dte.items.size(),
                                   (A.use_rir?A.rir_rt60:0.0),0.0,A.signal_mode,
                                   A.room_lx,A.room_ly,A.room_lz);
                    ftest.flush();
                    cerr<<"[FAIR] rep="<<rep<<" "<<name<<" gate="<<best_gate
                        <<" F1@5="<<fair_f1(m.tp5,m.fp5,m.fn5)
                        <<" matched_MAE="<<fair_matched_mae(m)<<" pMAE5="<<fair_pmae5(m)<<"\n";
                };
                hybrid_one("srp_"+op_tag+"_hybrid",val_srp,test_srp,srp_thr);
                hybrid_one(cnn_name+"_"+op_tag+"_hybrid",val_cnn,test_cnn,cnn_thr);
            }
        }

        // --- Non-neural geometry baselines (reviewer request): does a simple
        // consistency map, with NO network, reproduce the CNN's advantage? ---
        auto make_geom_maps=[&](const Dataset&D,vector<vector<float>>&cons,vector<vector<float>>&srpxc){
            cons.resize(D.items.size()); srpxc.resize(D.items.size());
            for(size_t i=0;i<D.items.size();++i){
                cons[i]=build_geom_consistency_map(D.items[i],geom,F,S,G);
                const vector<float>& sm=(&D==&Dva)?val_srp[i]:test_srp[i];
                srpxc[i].resize(G);
                for(int g=0;g<G;++g) srpxc[i][g]=sm[g]*cons[i][g]; // SRP x consistency
            }
        };
        vector<vector<float>> val_cons,val_srpxc,test_cons,test_srpxc;
        make_geom_maps(Dva,val_cons,val_srpxc); make_geom_maps(Dte,test_cons,test_srpxc);

        auto eval_extra=[&](const string&name,const vector<vector<float>>&valm,const vector<vector<float>>&testm){
            double thr=select_threshold(name,valm);
            FairMetrics m=evaluate_score_maps(testm,Dte,nsrc,thr,A.min_sep_deg);
            // Latency is not measured for the non-neural baselines: mark NaN rather
            // than reporting a misleading zero. w_phys is not used by them -> 0.
            m.frontend_ms_per_sample=std::nan(""); m.post_ms_per_sample=std::nan("");
            write_fair_row(ftest,name,"test",rep,nsrc,A.snr,thr,m,Dte.items.size(), (A.use_rir?A.rir_rt60:0.0), 0.0, A.signal_mode, A.room_lx, A.room_ly, A.room_lz);
            ftest.flush();
            cerr<<"[FAIR] rep="<<rep<<" "<<name<<" thr="<<thr
                <<" F1@5="<<fair_f1(m.tp5,m.fp5,m.fn5)<<" recall="<<fair_recall(m.tp5,m.fn5)
                <<" matched_MAE="<<fair_matched_mae(m)<<" pMAE5="<<fair_pmae5(m)<<"\n";
        };
        eval_extra("consistency_only",val_cons,test_cons);
        eval_extra("srp_x_consistency",val_srpxc,test_srpxc);
    }
    cerr<<"[FAIR] wrote "<<sweep_path<<", "<<test_path<<", "<<manifest_path;
    if(A.cnn_cross_spectral || A.cs_rerank) cerr<<", "<<csdiag_path;
    cerr<<"\n";
}

static void run_article_ablation(Args A){
    cerr << "[ARTICLE_ABLATION] running feature/physics ablation...\n";
    cerr << "[ARTICLE_ABLATION] CSV is updated after every completed run. SNR=" << A.snr << " dB\n";
    const int Rrep=max(1,A.repeats);
    const double wphys=(A.w_phys>0?A.w_phys:0.05);
    const double wphase=(A.w_phase>0?A.w_phase:0.02);
    vector<ArticleCfg> cfgs = {
        {"gcc_phat", true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"gcc_cc",   true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"gcc_roth", true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"gcc_scot", true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"srp_phat_multipeak", true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"mlp_raw", false, PhysMode::Off, 0.0, 0.0, 0, false},
        {"mlp_tanh", false, PhysMode::Off, 0.0, 0.0, 1, false},
        {"pinn_geom", false, PhysMode::Geom, wphys, 0.0, 1, false},
        {"pinn_phase", false, PhysMode::Phase, 0.0, wphase, 1, false}
    };
    vector<ExpResult> R; vector<string> tags;
    if(A.resume) article_load_raw_csv("article_ablation_raw.csv", R, tags, "scenario");
    // Use the requested --snr value here. Full SNR sweep belongs to --auto_exp.
    vector<double> snrs={A.snr};
    for(double snr: snrs){
        for(int nsrc: {1, max(2,A.slots)}){
            for(const auto& c: cfgs){
                for(int rep=0; rep<Rrep; ++rep){
                    if(A.resume && article_already_done(R,tags,c.name,nsrc,snr,rep,"ablation")){
                        cerr << "[RESUME] skip ablation " << c.name << " nsrc=" << nsrc << " rep=" << rep << "\n";
                        continue;
                    }
                    R.push_back(run_article_cfg_once(A,c,nsrc,snr,rep,"ablation",
                                                         1.0,1.0,0,0,
                                                         nsrc, nsrc, nsrc));
                    tags.push_back("ablation");
                    write_article_extra_csv(R, "article_ablation_raw.csv", "scenario", tags);
                    write_article_summary_csv(R, "article_ablation_summary.csv", "scenario", tags);
                }
            }
        }
    }
    write_article_extra_csv(R, "article_ablation_raw.csv", "scenario", tags);
    write_article_summary_csv(R, "article_ablation_summary.csv", "scenario", tags);
    article_plot_fig1_mae_by_method(R, max(2,A.slots));
    article_plot_fig2_f1_multi(R, max(2,A.slots));
    article_plot_fig3_runtime_multi(R, max(2,A.slots));
    article_plot_fig4_mae_vs_runtime(R, max(2,A.slots));
    article_plot_fig7_ablation_components(R, max(2,A.slots));
    cerr << "[ARTICLE_ABLATION] -> article_ablation_raw.csv, article_ablation_summary.csv, article_fig1..4, article_fig7 SVG\n";
}

static void run_article_reverb(Args A){
    cerr << "[ARTICLE_REVERB] running reverberation sweep...\n";
    const int Rrep=max(1,A.repeats);
    const double wphase=(A.w_phase>0?A.w_phase:0.02);
    vector<ArticleCfg> cfgs = {
        {"gcc_phat", true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"srp_phat_multipeak", true, PhysMode::Off, 0.0, 0.0, 1, true},
        {"mlp_tanh", false, PhysMode::Off, 0.0, 0.0, 1, false},
        {"pinn_phase", false, PhysMode::Phase, 0.0, wphase, 1, false}
    };
    vector<ExpResult> R; vector<string> echo_col;
    if(A.resume) article_load_raw_csv("article_reverb_raw.csv", R, echo_col, "test_echoes");
    // Echo levels: {0,1,2,4,6} if a higher max is requested via --reverb_echoes (default keeps {0,1,2,3}).
    std::vector<int> echo_levels = (A.reverb_echoes>3 ? std::vector<int>{0,2,4,6,8} : std::vector<int>{0,1,2,3});
    for(int echoes: echo_levels){
        for(const auto& c: cfgs){
            for(int rep=0; rep<Rrep; ++rep){
                const int nsrc = max(2,A.slots);
                if(A.resume && article_already_done(R,echo_col,c.name,nsrc,A.snr,rep,to_string(echoes))){
                    cerr << "[RESUME] skip reverb echoes=" << echoes << " " << c.name << " rep=" << rep << "\n";
                    continue;
                }
                // Train AND test at the same echo level (matched-condition training),
                // so learned models actually see reverberation during training — this
                // is the setting where DNN-DOA methods are reported to beat SRP-PHAT.
                R.push_back(run_article_cfg_once(A,c,nsrc,A.snr,rep,"reverb",
                                                 1.0,1.0,echoes,echoes,
                                                 nsrc, nsrc, nsrc));
                echo_col.push_back(to_string(echoes));
                write_article_extra_csv(R, "article_reverb_raw.csv", "test_echoes", echo_col);
                write_article_summary_csv(R, "article_reverb_summary.csv", "test_echoes", echo_col);
            }
        }
    }
    write_article_extra_csv(R, "article_reverb_raw.csv", "test_echoes", echo_col);
    write_article_summary_csv(R, "article_reverb_summary.csv", "test_echoes", echo_col);
    article_plot_fig6_reverb_robustness(R, echo_col);
    cerr << "[ARTICLE_REVERB] -> article_reverb_raw.csv, article_reverb_summary.csv, article_fig6 SVG\n";
}

static void run_article_generalization(Args A){
    cerr << "[ARTICLE_GENERALIZATION] running domain-shift tests...\n";
    const int Rrep=max(1,A.repeats);
    const double wphase=(A.w_phase>0?A.w_phase:0.02);
    ArticleCfg c{"pinn_phase", false, PhysMode::Phase, 0.0, wphase, 1, false};
    const int train_nsrc = max(2,A.slots);
    const int more_nsrc  = max(train_nsrc + 1, 4);
    struct Scenario{
        string name; double train_snr; double val_snr; double dscale; int train_nsrc_max; int val_nsrc_max; int val_exact_nsrc; int echoes;
    };
    // For low_snr the model TRAINS at the nominal SNR and is TESTED at -5 dB
    // (genuine distribution shift); other scenarios keep train==val SNR.
    vector<Scenario> S = {
        {"in_distribution", A.snr, A.snr, 1.0, train_nsrc, train_nsrc, train_nsrc, 0},
        {"low_snr", A.snr, -5.0, 1.0, train_nsrc, train_nsrc, train_nsrc, 0},
        {"geometry_plus_10pct", A.snr, A.snr, 1.1, train_nsrc, train_nsrc, train_nsrc, 0},
        {"unseen_reverb", A.snr, A.snr, 1.0, train_nsrc, train_nsrc, train_nsrc, 2},
        {"more_sources_than_train", A.snr, A.snr, 1.0, train_nsrc, more_nsrc, more_nsrc, 0}
    };
    vector<ExpResult> R; vector<string> scen_col;
    if(A.resume) article_load_raw_csv("article_generalization_raw.csv", R, scen_col, "scenario");
    for(const auto& sc:S){
        for(int rep=0; rep<Rrep; ++rep){
            if(A.resume && article_already_done(R,scen_col,c.name,sc.val_nsrc_max,sc.val_snr,rep,sc.name)){
                cerr << "[RESUME] skip generalization " << sc.name << " rep=" << rep << "\n";
                continue;
            }
            R.push_back(run_article_cfg_once(A,c,sc.val_nsrc_max,sc.train_snr,rep,sc.name,1.0,sc.dscale,0,sc.echoes,
                                             sc.train_nsrc_max, sc.val_nsrc_max, sc.val_exact_nsrc, sc.val_snr));
            scen_col.push_back(sc.name);
            write_article_extra_csv(R, "article_generalization_raw.csv", "scenario", scen_col);
            write_article_summary_csv(R, "article_generalization_summary.csv", "scenario", scen_col);
        }
    }
    write_article_extra_csv(R, "article_generalization_raw.csv", "scenario", scen_col);
    write_article_summary_csv(R, "article_generalization_summary.csv", "scenario", scen_col);
    cerr << "[ARTICLE_GENERALIZATION] -> article_generalization_raw.csv, article_generalization_summary.csv\n";
}

static void run_article_complexity(Args A){
    cerr << "[ARTICLE_COMPLEXITY] writing complexity/inference table...\n";
    FeatConf F=make_feat_conf_from_args(A);
    SynthConf S=make_synth_conf_from_args(A);
    MicGeom geom=MicGeom::equilateral(A.d);
    RNG rng(A.seed+909);
    auto shp=infer_shape(F);
    int inDim=shp.total();
    int outDim=A.slots*slot_out_dim(A.no_amp,A.emb_dim);
    MLP net(inDim,A.h1,A.h2,outDim); net.set_layout(A.no_amp, A.emb_dim);
    Dataset D=make_dataset((size_t)max(200,A.val), geom, S, F, rng, A.nsrc_max);
    int Ntest=min(1000,(int)D.items.size());
    Timer tm;
    for(int i=0;i<Ntest;i++){ auto y=net.forward_slots(D.items[i].feat.x,A.slots); (void)y; }
    double mh_ms=tm.ms()/max(1,Ntest);
    Timer tg;
    for(int i=0;i<Ntest;i++){
        const auto& sm=D.items[i];
        double tau12=gcc_phat_tau(sm.sig[0],sm.sig[1],F.nfft,F.fs);
        double tau13=gcc_phat_tau(sm.sig[0],sm.sig[2],F.nfft,F.fs);
        double tau23=gcc_phat_tau(sm.sig[1],sm.sig[2],F.nfft,F.fs);
        auto u=direction_from_taus(geom,S.c,tau12,tau13,tau23); (void)u;
    }
    double gcc_ms=tg.ms()/max(1,Ntest);
    Timer tsrp;
    for(int i=0;i<Ntest;i++){
        auto dirs = srp_phat_multipeak_dirs(D.items[i], geom, F, S, A.slots,
                                            /*grid_points=*/720,
                                            /*rel_threshold=*/0.55,
                                            /*min_sep_deg=*/12.0);
        (void)dirs;
    }
    double srp_ms=tsrp.ms()/max(1,Ntest);
    ofstream f("article_complexity.csv");
    f << std::setprecision(17);
    f << "model,feature_dim,hidden1,hidden2,slots,output_dim,parameters,inference_ms_per_sample,samples_per_sec,notes\n";
    f << "GCC,"<<inDim<<",0,0,0,0,0,"<<gcc_ms<<","<<(gcc_ms>0?1000.0/gcc_ms:0.0)<<",single_peak_3_pairs\n";
    f << "SRP_PHAT_multipeak,"<<inDim<<",0,0,"<<A.slots<<",0,0,"<<srp_ms<<","<<(srp_ms>0?1000.0/srp_ms:0.0)<<",grid_720_multi_peak\n";
    f << "MLP_MH,"<<inDim<<","<<A.h1<<","<<A.h2<<","<<A.slots<<","<<outDim<<","<<mlp_param_count(inDim,A.h1,A.h2,outDim)<<","<<mh_ms<<","<<(mh_ms>0?1000.0/mh_ms:0.0)<<",forward_only_after_training\n";
    f << "PINN_Phase_inference,"<<inDim<<","<<A.h1<<","<<A.h2<<","<<A.slots<<","<<outDim<<","<<mlp_param_count(inDim,A.h1,A.h2,outDim)<<","<<mh_ms<<","<<(mh_ms>0?1000.0/mh_ms:0.0)<<",same_runtime_as_MLP_at_inference\n";
    cerr << "[ARTICLE_COMPLEXITY] -> article_complexity.csv\n";
}


// Швидкий автотест: MLP vs geom-PINN по SNR, з метриками точності (MAE) і стабільності слотів (switch rate).
static void run_quick_autotests(Args baseA){
    cerr << "[QUICK_AUTO] running quick tests (GCC vs MLP-mh vs PINN-geom vs PINN-phase)...\n";
    vector<ExpResult> R;

    const int Rrep = max(1, baseA.repeats);

    // компактний SNR sweep
    vector<double> snrs = { -10.0, -5.0, 0.0, 0.5, 1.0, 5.0, 7.5, 10.0 };

    const int nsrc_single = 1;
    const int nsrc_multi  = max(2, baseA.slots);
    const vector<int> nsrc_cases = { nsrc_single, nsrc_multi };

    struct Cfg{ string name; bool is_gcc; bool is_srp; PhysMode phys; double w_phys; double w_phase; };
    const double wphys_default  = (baseA.w_phys  > 0 ? baseA.w_phys  : 1.0);
    const double wphase_default = (baseA.w_phase > 0 ? baseA.w_phase : 0.02);
    vector<Cfg> cfgs = {
        {"gcc",                 true,  false, PhysMode::Off,   0.0,          0.0},
        {"srp_phat_multipeak",  false, true,  PhysMode::Off,   0.0,          0.0},
        {"mlp_mh",              false, false, PhysMode::Off,   0.0,          0.0},
        {"pinn_geom",           false, false, PhysMode::Geom,  wphys_default,0.0},
        {"pinn_phase",          false, false, PhysMode::Phase, 0.0,          wphase_default}
    };

    auto mean_std = [&](const vector<double>& v)->pair<double,double>{
        if(v.empty()) return {NAN, NAN};
        double m=0; for(double x: v) m+=x; m/= (double)v.size();
        if(v.size()<2) return {m, 0.0};
        double s=0; for(double x: v) s += (x-m)*(x-m);
        s = sqrt(s / (double)(v.size()-1));
        return {m, s};
    };

    MicGeom geom = MicGeom::equilateral(baseA.d);

    FeatConf F;
    F.nfft = baseA.nfft;
    F.hop  = baseA.nfft/2;
    F.fs   = baseA.fs;
    F.fmax = baseA.fmax;
    F.scale = baseA.feat_scale;
    F.phat  = (baseA.feat_phat!=0);
    F.norm_mode = baseA.feat_norm;
    F.feat_norm       = F.norm_mode;
    F.zscore_online = baseA.feat_zscore_online;
    F.feat_zscore_online = F.zscore_online;
    F.useAdditionalInputs = baseA.additionalInputs;

    SynthConf Sbase; 
    Sbase.fs=baseA.fs; Sbase.nfft=baseA.nfft; Sbase.nsamp=baseA.nfft; 
    Sbase.snr_db=baseA.snr; Sbase.d=baseA.d; 
    Sbase.c=343.0; Sbase.f0=1000.0;

    const int seq_count = 40;
    const int T = 25;

    vector<ExpResult> meanR, stdR;
    vector<ExpResult> rawR;

    for(double snr : snrs){
        for(int nsrc_case : nsrc_cases){
            for(const auto& c : cfgs){
                vector<double> v_mae, v_medae, v_amp, v_train_t, v_val_t, v_seq, v_sw, v_stab;
                vector<double> v_tp, v_fp, v_fn;
                vector<double> v_tp5,v_fp5,v_fn5,v_mtp5,v_tp10,v_fp10,v_fn10,v_mtp10,v_tp30,v_fp30,v_fn30,v_mtp30,v_pmae;
                vector<double> v_f1_5,v_f1_10,v_f1_30,v_pm5,v_pm10,v_pm30;

                for(int rep=0; rep<Rrep; ++rep){

                    unsigned seed_val = (unsigned)(baseA.seed + 10007u*(unsigned)rep + 131u*(unsigned)llround((snr+50.0)*10.0));
                    RNG rng_val(seed_val);

                    SynthConf S = Sbase;
                    S.snr_db = snr;

                    // спільна валідація для всіх методів у межах (snr,rep):
                    // для рядка nsrc=N валідуюємо рівно N джерел, а не випадково 1..N.
                    Dataset Dval = make_dataset_exact_sources((size_t)baseA.val, geom, S, F, rng_val, nsrc_case);
                    auto seq = make_sequence_samples(seq_count, T, geom, S, F, rng_val, nsrc_case);

                    ExpResult r;
                    r.name = c.name;
                    r.nsrc = nsrc_case;
                    r.snr_db = snr;
                    r.multihead = c.is_gcc ? 0 : 1;
                    r.phys_mode = phys_mode_to_cstr(c.phys);
                    r.w_phys = c.w_phys;
                    r.w_att  = baseA.w_att;
                    r.additional_inputs = baseA.additionalInputs ? 1 : 0;

                    if(c.is_gcc){
                        Timer tt;
                        // GCC: single dominant-peak direction, scored one-to-one
                        // (same rule as SRP and the neural models). No best-of-N.
                        double mae_sum=0.0; int mae_cnt=0;
                        long tp=0, fp=0, fn=0;
                        long tpA[3]={0,0,0}, fpA[3]={0,0,0}, fnA[3]={0,0,0}; double maeA[3]={0,0,0};
                        double mae_tp_sum=0.0;
                        const double tolsG[3]={5.0,10.0,30.0};
                        for(const auto& sm : Dval.items){
                            double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], F.nfft, F.fs);
                            double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], F.nfft, F.fs);
                            double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], F.nfft, F.fs);
                            auto u = direction_from_taus(geom, S.c, tau12, tau13, tau23);
                            std::vector<std::array<double,2>> preds = { { u[0], u[1] } };
                            int N=(int)sm.u_gt.size();
                            auto tpm = optimal_angle_matches(preds, sm.u_gt, 5.0);
                            int mt=(int)tpm.size();
                            tp += mt; fp += max(0,(int)preds.size()-mt); fn += max(0, N-mt);
                            { double es=0.0; for(auto&m:tpm) es+=m.angle_deg; mae_tp_sum+=es; }
                            for(int ti=0;ti<3;++ti){ auto mm=optimal_angle_matches(preds,sm.u_gt,tolsG[ti]); int t2=(int)mm.size(); double es=0; for(auto&m:mm) es+=m.angle_deg; tpA[ti]+=t2; fpA[ti]+=max(0,(int)preds.size()-t2); fnA[ti]+=max(0,N-t2); maeA[ti]+=es; }
                            auto allm = optimal_angle_matches(preds, sm.u_gt, 180.0);
                            for(const auto& m: allm){ mae_sum += m.angle_deg; mae_cnt++; }
                        }
                        r.mae_deg   = (mae_cnt? mae_sum/mae_cnt : NAN);
                        r.medae_deg = r.mae_deg;
                        r.tp=(int)tp; r.fp=(int)fp; r.fn=(int)fn;
                        { long G=tp+fn; r.pmae_tp = G>0? (mae_tp_sum+90.0*fn)/(double)G : 0.0; }
                        r.tp5=(int)tpA[0]; r.fp5=(int)fpA[0]; r.fn5=(int)fnA[0]; r.mae_tp5=(tpA[0]>0?maeA[0]/tpA[0]:0.0);
                        r.tp10=(int)tpA[1]; r.fp10=(int)fpA[1]; r.fn10=(int)fnA[1]; r.mae_tp10=(tpA[1]>0?maeA[1]/tpA[1]:0.0);
                        r.tp30=(int)tpA[2]; r.fp30=(int)fpA[2]; r.fn30=(int)fnA[2]; r.mae_tp30=(tpA[2]>0?maeA[2]/tpA[2]:0.0);
                        r.repeat=rep; r.w_phase=c.w_phase;
                        r.amp_mae=0.0;
                        r.train_time=0.0;
                        r.val_time=tt.sec();

                        double sum=0.0; int cnt=0;
                        for(const auto& sm : seq){
                            double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], F.nfft, F.fs);
                            double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], F.nfft, F.fs);
                            double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], F.nfft, F.fs);
                            auto u = direction_from_taus(geom, S.c, tau12, tau13, tau23);
                            std::vector<std::array<double,2>> preds = { { u[0], u[1] } };
                            auto allm = optimal_angle_matches(preds, sm.u_gt, 180.0);
                            for(const auto& m: allm){ sum += m.angle_deg; cnt++; }
                        }
                        r.seq_mae_deg = (cnt? sum/cnt : NAN);
                        r.slot_switch_rate = NAN;
                        r.slot_stability = NAN;
                    }else if(c.is_srp){
                        // SRP-PHAT multi-peak: same candidate budget as neural slots.
                        Timer tt;
                        auto stt = validate_srp_phat_multisource(Dval, geom, F, S,
                                        baseA.slots, 5.0, 720, 0.55, 12.0);
                        r.val_time = tt.sec();
                        r.train_time = 0.0;
                        r.mae_deg   = stt.mae_deg_mh_best;
                        r.medae_deg = stt.med_deg_mh;
                        r.tp = stt.tp; r.fp = stt.fp; r.fn = stt.fn;
                        r.pmae_tp = stt.pmae_tp;
                        r.tp5=stt.tp_at[0]; r.fp5=stt.fp_at[0]; r.fn5=stt.fn_at[0]; r.mae_tp5=(stt.tp_at[0]>0?stt.mae_tp_at[0]/stt.tp_at[0]:0.0);
                        r.tp10=stt.tp_at[1]; r.fp10=stt.fp_at[1]; r.fn10=stt.fn_at[1]; r.mae_tp10=(stt.tp_at[1]>0?stt.mae_tp_at[1]/stt.tp_at[1]:0.0);
                        r.tp30=stt.tp_at[2]; r.fp30=stt.fp_at[2]; r.fn30=stt.fn_at[2]; r.mae_tp30=(stt.tp_at[2]>0?stt.mae_tp_at[2]/stt.tp_at[2]:0.0);
                        r.repeat=rep; r.w_phase=c.w_phase;
                        r.amp_mae = 0.0;
                        // sequence MAE on the same seq set
                        double sum=0.0; int cnt=0;
                        for(const auto& sm : seq){
                            auto preds = srp_phat_multipeak_dirs(sm, geom, F, S, baseA.slots, 720, 0.55, 12.0);
                            auto ms2 = optimal_angle_matches(preds, sm.u_gt, 180.0);
                            for(const auto& mm : ms2){ sum += mm.angle_deg; cnt++; }
                        }
                        r.seq_mae_deg = (cnt? sum/cnt : NAN);
                        r.slot_switch_rate = NAN;
                        r.slot_stability = NAN;
                    }else{
                        Args A = baseA;
                        A.snr = snr;
                        A.phys_mode = c.phys;
                        A.w_phys = c.w_phys;
                        A.w_phase = c.w_phase;

                        auto shp = infer_shape(F);
                        int inDim  = shp.total();
                        int outDim = A.slots * slot_out_dim(A.no_amp, A.emb_dim);

                        // тренувальні дані (окремий RNG)
                        unsigned seed_train = seed_val ^ 0x9e3779b9u;
                        RNG rng_train(seed_train);
                        A.nsrc_max = nsrc_case;
                        auto Dtr = make_dataset((size_t)A.train, geom, S, F, rng_train, A.nsrc_max);

                        // Repetition-dependent init seed (shared across learned
                        // methods within a rep, different between reps) — same
                        // scheme as the article workflows, so Figure 2's SNR sweep
                        // uses genuinely independent initializations per repetition.
                        const std::uint64_t init_seed = (std::uint64_t)baseA.seed + 900001ull*(std::uint64_t)(rep+1);
                        MLP net(inDim, A.h1, A.h2, outDim, init_seed); net.set_layout(A.no_amp, A.emb_dim);

                        Timer ttr;
                        for(int e=1; e<=A.epochs; ++e){
                            train_epoch_multihead(net, Dtr, geom, S, A.batch, (float)A.lr, rng_train, A.slots, A);
                        }
                        r.train_time = ttr.sec();

                        Timer tv;
                        auto st = validate_multihead(net, Dval, geom, F, S, A.slots, A.th_s, 5.0);
                        r.val_time = tv.sec();

                        r.mae_deg   = st.mae_deg_mh_best; // unthresholded one-to-one localization MAE
                        r.medae_deg = st.med_deg_mh;
                        r.tp = st.tp; r.fp = st.fp; r.fn = st.fn;
                        r.amp_mae = st.amp_mae;
                        r.repeat = rep;
                        r.w_phase = c.w_phase;
                        r.pmae_tp = st.pmae_tp;
                        r.tp5=st.tp_at[0]; r.fp5=st.fp_at[0]; r.fn5=st.fn_at[0];
                        r.tp10=st.tp_at[1]; r.fp10=st.fp_at[1]; r.fn10=st.fn_at[1];
                        r.tp30=st.tp_at[2]; r.fp30=st.fp_at[2]; r.fn30=st.fn_at[2];
                        r.mae_tp5 =(st.tp_at[0]>0? st.mae_tp_at[0]/st.tp_at[0]:0.0);
                        r.mae_tp10=(st.tp_at[1]>0? st.mae_tp_at[1]/st.tp_at[1]:0.0);
                        r.mae_tp30=(st.tp_at[2]>0? st.mae_tp_at[2]/st.tp_at[2]:0.0);

                        // seq metrics на тому ж seq
                        auto ss = validate_multihead_sequence(net, seq_count, T, geom, S, F, rng_train, A.slots, A.slots, A.th_s, A.inertia, 30.0, /*emb_dim=*/A.emb_dim, /*w_track_emb=*/A.w_track_emb, /*track_emb_scale_deg=*/A.track_emb_scale_deg, &seq);
                        r.seq_mae_deg = ss.seq_mae_deg;
                        r.slot_switch_rate = ss.slot_switch_rate;
                        r.slot_stability = ss.slot_stability;
                    }

                    rawR.push_back(r);

                    v_mae.push_back(r.mae_deg);
                    v_medae.push_back(r.medae_deg);
                    v_amp.push_back(r.amp_mae);
                    v_train_t.push_back(r.train_time);
                    v_val_t.push_back(r.val_time);
                    v_seq.push_back(r.seq_mae_deg);
                    v_sw.push_back(r.slot_switch_rate);
                    v_stab.push_back(r.slot_stability);
                    v_tp.push_back((double)r.tp);
                    v_fp.push_back((double)r.fp);
                    v_fn.push_back((double)r.fn);
                    v_tp5.push_back((double)r.tp5); v_fp5.push_back((double)r.fp5); v_fn5.push_back((double)r.fn5); v_mtp5.push_back(r.mae_tp5);
                    v_tp10.push_back((double)r.tp10); v_fp10.push_back((double)r.fp10); v_fn10.push_back((double)r.fn10); v_mtp10.push_back(r.mae_tp10);
                    v_tp30.push_back((double)r.tp30); v_fp30.push_back((double)r.fp30); v_fn30.push_back((double)r.fn30); v_mtp30.push_back(r.mae_tp30);
                    v_pmae.push_back(r.pmae_tp);
                    v_f1_5.push_back(metric_f1(r.tp5,r.fp5,r.fn5));
                    v_f1_10.push_back(metric_f1(r.tp10,r.fp10,r.fn10));
                    v_f1_30.push_back(metric_f1(r.tp30,r.fp30,r.fn30));
                    { long g=(long)r.tp5+r.fn5;  v_pm5.push_back( g>0?(r.mae_tp5*r.tp5+90.0*r.fn5)/g:0.0 ); }
                    { long g=(long)r.tp10+r.fn10; v_pm10.push_back(g>0?(r.mae_tp10*r.tp10+90.0*r.fn10)/g:0.0); }
                    { long g=(long)r.tp30+r.fn30; v_pm30.push_back(g>0?(r.mae_tp30*r.tp30+90.0*r.fn30)/g:0.0); }

                    cerr << "[QUICK_AUTO] snr="<<snr<<" rep="<<rep+1<<"/"<<Rrep<<" "<<c.name
                         << " MAE="<<fmt(r.mae_deg,2)<<"° seqMAE="<<fmt(r.seq_mae_deg,2)
                         << "° switch="<<fmt(r.slot_switch_rate*100.0,2)<<"%\\n";
                }

                ExpResult m, s;
                m.name=c.name; m.nsrc=nsrc_case; m.snr_db=snr; m.multihead=c.is_gcc?0:1;
                m.phys_mode=phys_mode_to_cstr(c.phys); m.w_phys=c.w_phys; m.w_att=baseA.w_att;
                m.additional_inputs=baseA.additionalInputs?1:0;

                auto ms = mean_std(v_mae);   m.mae_deg=ms.first;   s.mae_deg=ms.second;
                ms = mean_std(v_medae);      m.medae_deg=ms.first; s.medae_deg=ms.second;
                ms = mean_std(v_amp);        m.amp_mae=ms.first;   s.amp_mae=ms.second;
                ms = mean_std(v_train_t);    m.train_time=ms.first; s.train_time=ms.second;
                ms = mean_std(v_val_t);      m.val_time=ms.first;  s.val_time=ms.second;
                ms = mean_std(v_seq);        m.seq_mae_deg=ms.first; s.seq_mae_deg=ms.second;
                ms = mean_std(v_sw);         m.slot_switch_rate=ms.first; s.slot_switch_rate=ms.second;
                ms = mean_std(v_stab);       m.slot_stability=ms.first; s.slot_stability=ms.second;

                { auto a=mean_std(v_tp); m.tp=(int)llround(a.first); s.tp=(int)llround(a.second); m.tp_avg=a.first; m.tp_sd=a.second; }
                { auto a=mean_std(v_fp); m.fp=(int)llround(a.first); s.fp=(int)llround(a.second); m.fp_avg=a.first; m.fp_sd=a.second; }
                { auto a=mean_std(v_fn); m.fn=(int)llround(a.first); s.fn=(int)llround(a.second); m.fn_avg=a.first; m.fn_sd=a.second; }
                m.w_phase=c.w_phase;
                { auto a=mean_std(v_pmae); m.pmae_tp=a.first; m.pmae_tp_avg=a.first; m.pmae_tp_sd=a.second; }
                { auto a=mean_std(v_f1_5);  m.f1_5_avg=a.first;  m.f1_5_sd=a.second; }
                { auto a=mean_std(v_f1_10); m.f1_10_avg=a.first; m.f1_10_sd=a.second; }
                { auto a=mean_std(v_f1_30); m.f1_30_avg=a.first; m.f1_30_sd=a.second; }
                { auto a=mean_std(v_pm5);   m.pmae5_avg=a.first;  m.pmae5_sd=a.second; }
                { auto a=mean_std(v_pm10);  m.pmae10_avg=a.first; m.pmae10_sd=a.second; }
                { auto a=mean_std(v_pm30);  m.pmae30_avg=a.first; m.pmae30_sd=a.second; }
                m.tp5=(int)llround(mean_std(v_tp5).first); m.fp5=(int)llround(mean_std(v_fp5).first); m.fn5=(int)llround(mean_std(v_fn5).first); m.mae_tp5=mean_std(v_mtp5).first;
                m.tp10=(int)llround(mean_std(v_tp10).first); m.fp10=(int)llround(mean_std(v_fp10).first); m.fn10=(int)llround(mean_std(v_fn10).first); m.mae_tp10=mean_std(v_mtp10).first;
                m.tp30=(int)llround(mean_std(v_tp30).first); m.fp30=(int)llround(mean_std(v_fp30).first); m.fn30=(int)llround(mean_std(v_fn30).first); m.mae_tp30=mean_std(v_mtp30).first;

                meanR.push_back(m);
                stdR.push_back(s);
            }
        }
    }

    write_exp_csv(rawR, "quick_results_raw.csv");
    write_exp_csv_meanstd(meanR, stdR, Rrep, "quick_results.csv");
    cerr << "[QUICK_AUTO] raw -> quick_results_raw.csv\\n";
    cerr << "[QUICK_AUTO] mean±std -> quick_results.csv\\n";

    // plots: MAE vs SNR separately for 1src and multi
    auto filter_nsrc = [&](int nsrc_case){
        std::vector<ExpResult> out;
        for(const auto& r : meanR) if(r.nsrc==nsrc_case) out.push_back(r);
        return out;
    };
    svg_plot_mae_vs_snr(filter_nsrc(nsrc_single), "quick_mae_vs_snr_1src.svg");
    svg_plot_mae_vs_snr(filter_nsrc(nsrc_multi),  "quick_mae_vs_snr_multi.svg");

    // "гістограма точності" (F1 = 2tp/(2tp+fp+fn)) як bar-chart по (SNR, method)
    // Primary-tolerance (5 deg) F1 is the correctly aggregated mean of per-run F1
    // (r.f1_5_avg), NOT F1 recomputed from averaged rounded counts.
    auto f1_of = [](const ExpResult& r)->double{ return r.f1_5_avg; };

    auto write_f1_csv = [&](const std::string& path_csv){
        std::ofstream f(path_csv);
        if(!f.is_open()) return;
        f << std::setprecision(17);
        f << "method,nsrc,snr_db,f1_5_mean,f1_5_std,f1_10_mean,f1_30_mean\n";
        for(const auto& r : meanR){
            f << r.name << "," << r.nsrc << "," << r.snr_db << ","
              << r.f1_5_avg << "," << r.f1_5_sd << ","
              << r.f1_10_avg << "," << r.f1_30_avg << "\n";
        }
    };
    write_f1_csv("quick_f1.csv");

    auto save_f1_bars_svg = [&](int nsrc_case, const std::string& out_svg){
        // stable method order
        std::vector<std::string> methods = {"gcc","mlp_mh","pinn_geom","pinn_phase"};

        // snr -> method -> f1
        std::map<double, std::map<std::string,double>> M;
        for(const auto& r : meanR){
            if(r.nsrc!=nsrc_case) continue;
            M[r.snr_db][r.name] = f1_of(r);
        }
        if(M.empty()) return;

        const int W=1100, H=420, L=60, Rm=220, T=30, B=60;
        const int AxW = W - L - Rm;
        const int AxH = H - T - B;
        auto Y = [&](double v){
            v = std::max(0.0, std::min(1.0, v));
            return T + (1.0 - v) * AxH;
        };

        std::ofstream f(out_svg);
        if(!f.is_open()) return;
        f << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
        f << "<rect width='100%' height='100%' fill='white'/>\n";
        // axes
        f << "<line x1='"<<L<<"' y1='"<<(T+AxH)<<"' x2='"<<(L+AxW)<<"' y2='"<<(T+AxH)<<"' stroke='black'/>\n";
        f << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(T+AxH)<<"' stroke='black'/>\n";
        f << "<text x='10' y='20' font-size='14'>F1</text>\n";
        f << "<text x='"<<(W/2-140)<<"' y='"<<(H-15)<<"' font-size='14'>F1 vs SNR (bars), nsrc="<<nsrc_case<<"</text>\n";

        // y ticks
        for(int i=0;i<=5;i++){
            double v=i/5.0;
            double yy=Y(v);
            f << "<line x1='"<<(L-4)<<"' y1='"<<yy<<"' x2='"<<L<<"' y2='"<<yy<<"' stroke='black'/>\n";
            f << "<text x='"<<(L-38)<<"' y='"<<(yy+4)<<"' font-size='11'>"<<fmt(v,2)<<"</text>\n";
        }

        const int G = (int)M.size();
        const int K = (int)methods.size();
        double groupW = (double)AxW / std::max(1, G);
        double barW = groupW / (K + 1);

        int gi=0;
        for(const auto& kv : M){
            double snr = kv.first;
            double gx0 = L + gi*groupW;

            // snr label
            f << "<text x='"<<(gx0+groupW*0.35)<<"' y='"<<(T+AxH+30)<<"' font-size='11'>"<<fmt(snr,0)<<"</text>\n";

            for(int ki=0; ki<K; ++ki){
                const auto& mn = methods[ki];
                double v=0.0;
                auto it = kv.second.find(mn);
                if(it!=kv.second.end()) v = it->second;
                double x = gx0 + barW*0.5 + ki*barW;
                double y = Y(v);
                double h = (T+AxH) - y;
                f << "<rect x='"<<x<<"' y='"<<y<<"' width='"<<barW<<"' height='"<<h<<"' fill='gray' stroke='black' stroke-width='0.5'/>\n";
            }
            gi++;
        }

        // legend
        int lx=L+AxW+15, ly=T+25;
        f << "<text x='"<<lx<<"' y='"<<(ly-12)<<"' font-size='12'>Methods</text>\n";
        for(const auto& mn : methods){
            f << "<rect x='"<<lx<<"' y='"<<(ly-10)<<"' width='12' height='12' fill='gray' stroke='black'/>\n";
            f << "<text x='"<<(lx+18)<<"' y='"<<ly<<"' font-size='12'>"<<mn<<"</text>\n";
            ly += 18;
        }

        f << "</svg>\n";
    };

    save_f1_bars_svg(nsrc_single, "quick_f1_hist_1src.svg");
    save_f1_bars_svg(nsrc_multi,  "quick_f1_hist_multi.svg");
    article_plot_fig5_mae_vs_snr(meanR, nsrc_multi, "Fig2.svg");

    cerr << "[QUICK_AUTO] plots -> quick_mae_vs_snr_*.svg, quick_f1_hist_*.svg, quick_f1.csv, Fig2.svg\n";
}

// запустити набір експериментів: GCC, MLP, PINN, 1 src / multi-src
static void run_auto_experiments(Args baseA){
    // Article-only automated benchmark.
    // Keeps only the experiment protocol described in the papers:
    //   GCC baseline; MLP multi-head; PINN-Geom; PINN-Phase;
    //   SNR sweep {-10,-5,0,0.5,1,5,7.5,10};
    //   single-source and multi-source scenes.
    //
    // Repeats are controlled by --repeats N. The function writes both
    // raw per-repeat measurements and mean/std summaries, including
    // train_time and val_time.
    if(baseA.repeats < 1) baseA.repeats = 1;
    std::cerr << "[AUTO] article-only experiments, repeats=" << baseA.repeats << "\n";
    run_quick_autotests(baseA);
}

// ---------- Стрес-тести: noise sweep + domain shift ----------
// ВАЖЛИВО: ці тести не тренують нові моделі. Вони беруть уже натренований net
// і ганяють його по нових валідаційних датасетах з іншим SNR / геометрією.
void run_stress_tests(const Args& A, const MLP& net,
                      const MicGeom& geom_base,
                      const FeatConf& F_base,
                      const SynthConf& S_base)
{
    if(!A.multihead){
        cerr << "[STRESS] multi-head вимкнено, стрес-тести пропускаємо\n";
        return;
    }

    cerr << "[STRESS] running noise sweep + domain shift tests...\n";
    RNG rng(A.seed + 123456);

    // --- 1) Noise sweep: SNR = 20, 10, 0, -5 dB ---
    vector<double> snrs = { 20.0, 10.0, 0.0, -5.0 };
    vector<StressNoisePoint> noise_pts;
    for(double snr : snrs){
        SynthConf S = S_base;
        S.snr_db = snr;

        auto D = make_dataset(A.val, geom_base, S, F_base, rng, A.nsrc_max);
        auto st = validate_multihead(net, D, geom_base, F_base, S, A.slots, A.th_s);
        noise_pts.push_back({ snr, st.mae_deg_mh });
        cerr << "[STRESS][noise] SNR="<<snr<<" dB  MAE="<<st.mae_deg_mh<<"°\n";
    }
    svg_plot_stress_noise(noise_pts, "stress_noise_sweep.svg");

    // --- 2) Domain shift: clean→clean, clean→noisy, clean→geo+10% ---
    vector<StressDomainPoint> dom_pts;

    auto eval_dom = [&](const string& name, double snr, double d_scale){
        MicGeom geom = geom_base;
        SynthConf S = S_base;
        S.snr_db = snr;
        if (fabs(d_scale - 1.0) > 1e-6) {
            // трохи масштабнемо геометрію, як ніби реальні мікрофони трохи зсунулися
            geom = MicGeom::equilateral(A.d * d_scale);
            S.d  = A.d * d_scale;
        }
        auto D = make_dataset(A.val, geom, S, F_base, rng, A.nsrc_max);
        auto st = validate_multihead(net, D, geom, F_base, S, A.slots, A.th_s);
        dom_pts.push_back({ name, st.mae_deg_mh });
        cerr << "[STRESS][dom] "<<name<<"  MAE="<<st.mae_deg_mh<<"°\n";
    };

    // Вважаємо, що тренувалися на "clean": S_base.snr_db, геометрія A.d
    eval_dom("clean→clean",  S_base.snr_db, 1.0);
    eval_dom("clean→noisy",  0.0,           1.0);
    eval_dom("clean→geo+10%", S_base.snr_db, 1.1);

    svg_plot_stress_domain(dom_pts, "stress_domain_shift.svg");

    cerr << "[STRESS] done. SVG: stress_noise_sweep.svg, stress_domain_shift.svg\n";
}

// ---------- Main ----------
int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args A = parse_args(argc, argv);

    // propagate refinement params to globals (used in validation/inference helpers)
    g_refine_gcc    = A.refine_gcc;
    g_phase_phat    = A.phase_phat;
    g_dump_errors   = A.dump_errors;
    g_min_sep_deg   = A.min_sep_deg;
    g_calib_conf    = A.calib_conf;
    g_calib_sigma   = A.calib_sigma;
    g_optimal_match = A.optimal_match;
    if(A.signal_mode=="broadband") g_sig_mode=SigMode::Broadband;
    else if(A.signal_mode=="harmonic") g_sig_mode=SigMode::Harmonic;
    else if(A.signal_mode=="noisy") g_sig_mode=SigMode::Noisy;
    else g_sig_mode=SigMode::Tone;
    g_refine_th_s   = A.refine_th_s;
    g_refine_win_ms = A.refine_win_ms;

    cerr<<"[CFG] train="<<A.train<<" val="<<A.val<<" epochs="<<A.epochs<<" batch="<<A.batch
        <<" fs="<<A.fs<<" nfft="<<A.nfft<<" fmax="<<A.fmax<<" snr="<<A.snr<<"dB d="<<A.d
        <<" H=("<<A.h1<<","<<A.h2<<") lr="<<A.lr
        <<" w_phys="<<A.w_phys
        <<" phys="<<phys_mode_to_cstr(A.phys_mode)
        <<" mode="<<train_mode_to_cstr(A.train_mode)
        <<" es_pat="<<A.es_patience
        <<" budget="<<A.budget_sec<<"s"
        <<" additional inputs="<<(A.additionalInputs?"yes":"no")
        <<" refine_gcc="<<(A.refine_gcc?"yes":"no")
        <<" refine_th_s="<<(A.refine_th_s>=0.0?A.refine_th_s:A.th_s)
        <<" refine_win_ms="<<A.refine_win_ms
        <<" repeats="<<A.repeats
        <<"\n";

    RNG rng(A.seed);
    MicGeom geom = MicGeom::equilateral(A.d);

    FeatConf F; F.nfft=A.nfft; F.fs=A.fs; F.fmax=A.fmax;
    F.scale = A.feat_scale;
    F.phat  = (A.feat_phat!=0);
    F.norm_mode = A.feat_norm;
    F.zscore_online = (A.feat_zscore_online != 0);

    SynthConf S; S.fs=A.fs; S.nfft=A.nfft; S.nsamp=A.nfft; S.snr_db=A.snr; S.d=A.d;
    S.reverb_echoes=A.reverb_echoes;
    S.reverb_decay=A.reverb_decay;
    S.reverb_delay_min_ms=A.reverb_delay_min_ms;
    S.reverb_delay_max_ms=A.reverb_delay_max_ms;

    if(!A.rir_diagnostic_csv.empty()){
        SynthConf Sd=make_synth_conf_from_args(A); Sd.use_rir=true;
        write_rir_diagnostic_csv(A.rir_diagnostic_csv,geom,Sd);
        return 0;
    }

    // Automated article experiments are standalone; do not waste time generating
    // the normal single-run train/validation datasets before them.
    if (A.quick_auto){
        run_quick_autotests(A);
        return 0;
    }

    if (A.auto_exp){
        run_auto_experiments(A);
        return 0;
    }

    if (A.article_full){
        run_article_ablation(A);
        run_article_reverb(A);
        run_article_generalization(A);
        run_article_complexity(A);
        run_quick_autotests(A); // builds Figure 5 (MAE vs SNR)
        return 0;
    }

    if (A.article_epochs_sweep){
        run_article_epochs_sweep(A);
        return 0;
    }

    if (A.article_cnn_fair){
        run_article_cnn_fair(A);
        return 0;
    }

    if (A.article_cnn){
        cerr << "[WARNING] --article_cnn is a legacy command. Use --article_cnn_fair for publishable results.\n";
        run_article_cnn(A);
        return 0;
    }
    if (A.article_wphase_sweep){
        run_article_wphase_sweep(A);
        return 0;
    }
    if (A.article_wphys_sweep){
        run_article_wphys_sweep(A);
        return 0;
    }

    if (A.article_ablation || A.article_reverb || A.article_generalization || A.article_complexity){
        if(A.article_ablation)       run_article_ablation(A);
        if(A.article_reverb)         run_article_reverb(A);
        if(A.article_generalization) run_article_generalization(A);
        if(A.article_complexity)     run_article_complexity(A);
        return 0;
    }

    // Infer input size
    auto shp = infer_shape(F);
    int inDim = shp.total();
    cerr<<"[FEAT] pairs="<<shp.pairs<<" bins="<<shp.bins<<" comps="<<shp.comps<<"  inDim="<<inDim<<"\n";

    // Output size. Article model uses direction + confidence + mixture amplitude per slot.
    const int perSlot = slot_out_dim(A.no_amp, A.emb_dim);
    int outDim = A.multihead? (A.slots*perSlot) : 2;

    // Datasets
    auto Dtr = make_dataset(A.train, geom, S, F, rng, A.nsrc_max);
    auto Dval = make_dataset(A.val, geom, S, F, rng, A.nsrc_max);

    // Models
    // ВАЖЛИВО: у multi-head режимі out=slots*4 (ux,uy,s,a) на кожен слот
    MLP net(inDim, A.h1, A.h2, outDim); net.set_layout(A.no_amp, A.emb_dim);
    CTM ctm(inDim, A.ctm_h, A.ctm_T, 2);

    // Train
    double best_val_mh = 1e9;
    int    plateau_mh  = 0;
    // Для трьох протоколів порівняння тримаємо "найкращу" модель за валід. MAE
    MLP    best_net    = net;
    CTM    best_ctm    = ctm;
    double best_metric = 1e9;
    int    best_epoch  = 0;
    int    no_improve  = 0;
    Timer  t_train; // для budget-режиму
    for(int e=1;e<=A.epochs;e++){
        Timer te;
        float loss_main = 0.0f;
        if(A.multihead) loss_main = train_epoch_multihead(net, Dtr, geom, S, A.batch, (float)A.lr, rng, A.slots, A);
        else            loss_main = train_epoch(net, Dtr, A.batch, (float)A.lr, rng);
        float loss_ctm = A.compare ? train_epoch(ctm, Dtr, A.batch, (float)A.lr, rng) : 0.0f;
        auto st = A.multihead ? validate_multihead(net, Dval, geom, F, S, A.slots, A.th_s)
                              : validate(net, Dval, geom, F, S, A.compare ? &ctm : nullptr);

        // --- оновлення метрики для протоколів порівняння ---
        double cur_metric = A.multihead ? st.mae_deg_mh : st.mae_deg_mlp;
        if(!std::isfinite(cur_metric)) cur_metric = 1e9;
        if(cur_metric < best_metric){
            best_metric = cur_metric;
            best_epoch  = e;
            no_improve  = 0;
            best_net    = net;
            if(A.compare) best_ctm = ctm;
        }else{
            no_improve++;
        }

        // --- very small LR scheduler for multi-head ---
        if (A.multihead) {
            // Use TOP-S (slot with highest confidence) instead of filtered MAE:
            // filtered MAE is noisy / threshold-dependent and may stall LR too early.
            double cur = st.mae_deg_mh_top;
            // невеликий толеранс, щоб не реагувати на шум
            if (cur + 1e-3 < best_val_mh) {
                best_val_mh = cur;
                plateau_mh = 0;
            } else {
                plateau_mh++;
                if (plateau_mh >= 3 && A.lr > 1e-5) {
                    A.lr *= 0.5;
                    plateau_mh = 0;
                    // print LR in scientific to avoid "0.000" due to fixed precision
                    std::ostringstream oss;
                    oss.setf(std::ios::scientific);
                    oss << std::setprecision(3) << A.lr;
                    cerr << "[LR] plateau -> new lr=" << oss.str() << "\n";
                }
            }
        }

        auto fmt = [](double v, int p){
            ostringstream oss;
            oss.setf(std::ios::fixed);
            oss << setprecision(p) << v;
            return oss.str();
        };
        //cerr<<"[OLD_EPOCH "<<e<<"] "
        //    <<(A.multihead? "loss_mh=" : "loss_mlp=")
        //    <<fixed<<setprecision(6)<<loss_main
        //    <<(A.compare? ("  loss_ctm="+fmt(loss_ctm,6)) : "")
        //    <<(A.multihead? (" | val MH MAE="+fmt(st.mae_deg_mh,3)+" deg  TP="+to_string(st.tp)
        //                     +" FP="+to_string(st.fp)+" FN="+to_string(st.fn))
        //                   : (" | val MLP MAE="+fmt(st.mae_deg_mlp,3)+" deg"
        //                      +(A.compare? (" | val CTM MAE="+fmt(st.mae_deg_ctm,3)+" deg") : "")))
        //    <<" | val GCC MAE="<<setprecision(3)<<st.mae_deg_gcc<<" deg"
        //    <<" | agree<10deg="<<st.agree<<"/"<<st.n
        //    <<"  elapsed="<<setprecision(1)<<te.sec()<<"s\n";
        if(A.multihead){
            double prec = (st.tp+st.fp)>0? (double)st.tp/(st.tp+st.fp) : 0.0;
            double rec  = (st.tp+st.fn)>0? (double)st.tp/(st.tp+st.fn) : 0.0;
            cerr<<"\n[EPOCH "<<e<<"] loss_mh="<<fixed<<setprecision(6)<<loss_main
                <<" | val MH MAE(filtered)="<<setprecision(3)<<st.mae_deg_mh<<" deg"
                <<" | val MH MAE(top-s)="<<setprecision(3)<<st.mae_deg_mh_top<<" deg"
                <<" | val MH MAE(best-slot)="<<setprecision(3)<<st.mae_deg_mh_best<<" deg"
                <<"  P="<<setprecision(3)<<prec<<" R="<<setprecision(3)<<rec
                <<"  acc="<<setprecision(3)<<st.acc_rate
                <<" | val GCC MAE="<<setprecision(3)<<st.mae_deg_gcc<<" deg"
                <<(A.compare? (" | val CTM MAE="+fmt(st.mae_deg_ctm,3)+" deg") : "")
                <<"  elapsed="<<fmt(te.sec(),1)<<"s\n";
        }else{
            cerr<<"\n[EPOCH "<<e<<"] loss_mlp="<<fixed<<setprecision(6)<<loss_main
                <<"  loss_ctm="<<fixed<<setprecision(6)<<loss_ctm
                <<" | val MLP MAE="<<setprecision(3)<<st.mae_deg_mlp<<" deg"
                <<" | val GCC MAE="<<setprecision(3)<<st.mae_deg_gcc<<" deg"
                <<(A.compare? (" | val CTM MAE="+fmt(st.mae_deg_ctm,3)+" deg") : "")
                <<" | agree<10deg="<<st.agree<<"/"<<Dval.items.size()
                <<"  elapsed="<<fmt(te.sec(),1)<<"s\n";
        }

        // --- early stopping / budget-режим ---
        if(A.train_mode == TrainMode::EarlyStop &&
           A.es_patience>0 && no_improve>=A.es_patience){
            cerr<<"[ES] early stop at epoch "<<e
                <<" (best epoch="<<best_epoch
                <<", mae_deg="<<::fmt(best_metric,3)<<")\n";
            break;
        }
        // Глобальний time-budget: може спрацьовувати разом з early
        if(A.budget_sec>0.0){
            double elapsed = t_train.sec();
            if(elapsed >= A.budget_sec){
                cerr<<"[BUDGET] stop at epoch "<<e
                    <<" elapsed="<<::fmt(elapsed,1)<<"s"
                    <<" (limit="<<::fmt(A.budget_sec,1)<<"s"
                    <<", best epoch="<<best_epoch
                    <<", mae="<<::fmt(best_metric,3)<<")\n";
                break;
            }
        }
    }

    // Якщо був early-stop або budget – повертаємось до найкращої моделі
    if(A.train_mode != TrainMode::FixedEpochs){
        net = best_net;
        if(A.compare) ctm = best_ctm;
    }

    if(A.compare){
        string w2 = string("weights_ctm.txt");
        ofstream f(w2);
        // dump simple header + raw params for CTM (for reproducibility/debug)
        auto dump=[&](const vector<float>& v){ f<<v.size()<<"\n"; for(float x:v) f<<setprecision(9)<<x<<"\n"; };
        f<<"CTM "<<ctm.in<<" "<<ctm.h<<" "<<ctm.T<<" "<<2<<"\n";
        dump(ctm.A); dump(ctm.B); dump(ctm.b); dump(ctm.Wo); dump(ctm.bo);
        cerr<<"[SAVE] CTM weights -> "<<w2<<"\n";
    }

    // Save weights
    net.save(A.weights_out);
    cerr<<"[SAVE] weights -> "<<A.weights_out<<"\n";

    // ----- Summary table (MLP / CTM / GCC) після останньої валідації -----
    {
        auto st = validate(net, Dval, geom, F, S, A.compare? &ctm : nullptr);
        // Швидкості інференсу (MLP, CTM, GCC) на Ntest
        int Ntest = min(2000, (int)Dval.items.size());
        Timer t1; for(int i=0;i<Ntest;i++){ auto y=net.forward(Dval.items[i].feat.x); (void)y; }
        double mlp_t = t1.sec()/max(1,Ntest);
        double ctm_t = 0.0;
        if(A.compare){ Timer tct; for(int i=0;i<Ntest;i++){ (void)ctm.forward(Dval.items[i].feat.x); } ctm_t = tct.sec()/max(1,Ntest); }
        Timer t2;
        for(int i=0;i<Ntest;i++){
            const auto& sm = Dval.items[i];
            double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], F.nfft, F.fs);
            double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], F.nfft, F.fs);
            double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], F.nfft, F.fs);
            (void)direction_from_taus(geom, S.c, tau12, tau13, tau23);
        }
        double gcc_t = t2.sec()/max(1,Ntest);
        // ---- final validation to produce stFIN ----
        auto stFIN = A.multihead
            ? validate_multihead(net, Dval, geom, F, S, A.slots, A.th_s)
            : validate(net, Dval, geom, F, S, A.compare ? &ctm : nullptr);
    
        // ---- measure per-sample speed (ms) ----
        double ms_mlp=0, ms_ctm=0, ms_gcc=0;
        {
            Timer t; t.reset();
            for(const auto& sm: Dval.items){
                if(A.multihead){
                    volatile auto y = net.forward_best(sm.feat.x, A.slots);
                    (void)y;
                }else{
                    volatile auto y = net.forward(sm.feat.x);
                    (void)y;
                }
            }
            ms_mlp = t.ms() / max(1,(int)Dval.items.size());
        }
        {
            Timer t; t.reset();
            if(A.compare){
                for(const auto& sm: Dval.items){
                    volatile auto y = ctm.forward(sm.feat.x);
                    (void)y;
                }
                ms_ctm = t.ms() / max(1,(int)Dval.items.size());
            }else{
                ms_ctm = 0.0;
            }
        }
        {
            Timer t; t.reset();
            int Nfft = F.nfft;
            for(const auto& sm: Dval.items){
                double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], Nfft, F.fs);
                double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], Nfft, F.fs);
                double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], Nfft, F.fs);
                volatile auto u = direction_from_taus(geom, S.c, tau12, tau13, tau23);
                (void)u;
            }
            ms_gcc = t.ms() / max(1,(int)Dval.items.size());
        }
    
        // === SUMMARY (val) ===
        cerr<<"\n=== SUMMARY (val) ===\n";
        cerr<<"Model\tMAE(deg)\tSpeed (ms/sample)\n";
        cerr<<"GCC\t"<<fmt(stFIN.mae_deg_gcc,3)<<"\t\t"<<fmt(ms_gcc,3)<<"\n";
        if(A.multihead){
            cerr<<"MH\t"<<fmt(stFIN.mae_deg_mh,3)<<"\t\t"<<fmt(ms_mlp,3)<<"\n";
            cerr<<"MH(best)\t"<<fmt(stFIN.mae_deg_mh_best,3)<<"\t\t"<<fmt(ms_mlp,3)<<"\n";
        }else{
            cerr<<"MLP\t"<<fmt(stFIN.mae_deg_mlp,3)<<"\t\t"<<fmt(ms_mlp,3)<<"\n";
        }
        if(A.compare){
            cerr<<"CTM\t"<<fmt(stFIN.mae_deg_ctm,3)<<"\t\t"<<fmt(ms_ctm,3)<<"\n";
        }
        cerr<<"=====================\n\n";
    }

    // ----- Додаткові сценарії руху і графіки -----
    double dur_lin   = 10.0;
    double dur_accel = 10.0;
    double dur_turns = 10.0;
    auto trace_lin   = moving_sweep(net, (A.compare? &ctm : (decltype(&ctm))nullptr), geom, S, F, dur_lin,   rng, MotionProfile::LINEAR, A.slots);
    auto trace_accel = moving_sweep(net, (A.compare? &ctm : (decltype(&ctm))nullptr), geom, S, F, dur_accel, rng, MotionProfile::ACCEL, A.slots);
    auto trace_turns = moving_sweep(net, (A.compare? &ctm : (decltype(&ctm))nullptr), geom, S, F, dur_turns, rng, MotionProfile::TURNS, A.slots);

    // Основний графік (лінійний рух) — як було: A.svg_out
    save_svg(A.svg_out, trace_lin);
    cerr<<"[PLOT] SVG (linear) -> "<<A.svg_out<<"\n";
    // Додаткові графіки
    string svg_accel = string("azimuth_accel.svg");
    string svg_turns = string("azimuth_turns.svg");
    save_svg(svg_accel, trace_accel);
    save_svg(svg_turns, trace_turns);
    cerr<<"[PLOT] SVG (accel)  -> "<<svg_accel<<"\n";
    cerr<<"[PLOT] SVG (turns)  -> "<<svg_turns<<"\n";

    // Графіки абсолютних помилок
    string e_lin   = string("errors_linear.svg");
    string e_accel = string("errors_accel.svg");
    string e_turns = string("errors_turns.svg");
    save_svg_errors(e_lin,   trace_lin);
    save_svg_errors(e_accel, trace_accel);
    save_svg_errors(e_turns, trace_turns);
    cerr<<"[PLOT] ERR (linear) -> "<<e_lin<<"\n";
    cerr<<"[PLOT] ERR (accel)  -> "<<e_accel<<"\n";
    cerr<<"[PLOT] ERR (turns)  -> "<<e_turns<<"\n";

    // --- Новий контрольний прольот для багатьох джерел + відмальовування всіх GT і слотів ---
    auto trace_multi = moving_sweep_multi(net, geom, S, F, /*dur_s*/10.0, rng, /*K*/A.slots, /*th_s*/A.th_s);
    save_svg_multi("azimuth_multi1.svg", trace_multi, A.slots, A.th_s);
    cerr<<"[PLOT] SVG (multi)  -> azimuth_multi.svg\n";

    // --- Нові мультитести: (1) конвой, (2) незалежні, (3) K-1 (анти-фантом) ---
    auto tr_convoy = multi_test_convoy(net, geom, S, F, /*dur_s*/10.0, rng, /*K*/A.slots, /*th_s*/A.th_s);
    save_svg_multi("azimuth_multi_convoy1.svg", tr_convoy, A.slots, A.th_s);
    cerr<<"[PLOT] SVG (multi/convoy)   -> azimuth_multi_convoy.svg\n";

    auto tr_indep  = multi_test_independent(net, geom, S, F, /*dur_s*/10.0, rng, /*K*/A.slots, /*th_s*/A.th_s);
    save_svg_multi("azimuth_multi_indep1.svg", tr_indep, A.slots, A.th_s);
    cerr<<"[PLOT] SVG (multi/indep)    -> azimuth_multi_indep.svg\n";

    auto tr_miss   = multi_test_missing(net, geom, S, F, /*dur_s*/10.0, rng, /*K*/A.slots, /*th_s*/A.th_s);
    save_svg_multi("azimuth_multi_missing1.svg", tr_miss, A.slots, A.th_s);
    cerr<<"[PLOT] SVG (multi/missing)  -> azimuth_multi_missing.svg\n";

    double th_s = A.th_s; // поріг видимості слоту
    auto tr_cross = multi_test_crossing(net, geom, S, F, /*dur_s*/10.0, rng, A.slots, th_s);
    save_svg_multi("azimuth_multi_crossing1.svg", tr_cross, A.slots, th_s);
    cerr<<"[CROSS] saved "<<"azimuth_multi_crossing1.svg"<<"\n";

    // --- Двопанельні графіки (GT/MLP + |Δaz|) для multi-сцен (GT[0] vs best-slot) ---
    {
        std::vector<double> tt, gt, mlp;
        build_series_from_trace(tr_convoy, /*gt_idx=*/0, tt, gt, mlp);
        if(!tt.empty()) render_azimuth_with_errors_svg("azimuth_multi_convoy_errors.svg",
            "Convoy: GT[0] vs best-slot", tt, gt, mlp, /*GCC*/nullptr, /*CTM*/nullptr);
        build_series_from_trace(tr_indep, /*gt_idx=*/0, tt, gt, mlp);
        if(!tt.empty()) render_azimuth_with_errors_svg("azimuth_multi_indep_errors.svg",
            "Independent: GT[0] vs best-slot", tt, gt, mlp, /*GCC*/nullptr, /*CTM*/nullptr);
        build_series_from_trace(tr_miss, /*gt_idx=*/0, tt, gt, mlp);
        if(!tt.empty()) render_azimuth_with_errors_svg("azimuth_multi_missing_errors.svg",
            "Missing: GT[0] vs best-slot", tt, gt, mlp, /*GCC*/nullptr, /*CTM*/nullptr);
        build_series_from_trace(tr_cross, /*gt_idx=*/0, tt, gt, mlp);
        if(!tt.empty()) render_azimuth_with_errors_svg("azimuth_multi_crossing_errors.svg",
            "Crossing: GT[0] vs best-slot", tt, gt, mlp, /*GCC*/nullptr, /*CTM*/nullptr);
        cerr<<"[PLOT] SVG (errors)       -> azimuth_multi_*_errors.svg\n";
    }

    // --- Новий блок для амплітуд ---
    ofstream fa("amplitude_compare.csv");
    fa << "i,a_pred,a_gt,abs_err\n";

    vector<double> amp_pred, amp_gt, amp_err;
    for (size_t i = 0; i < Dval.items.size(); ++i) {
        const auto& sm = Dval.items[i];
        auto slots = net.forward_slots(sm.feat.x, A.slots);

        double pred_a = 0.0;
        double gt_a   = sm.a_gt.empty() ? 1.0 : sm.a_gt[0];

        if (!slots.empty() && !sm.u_gt.empty()) {
            // вибираємо слот, який найкраще узгоджується по азимуту з GT[0]
            int best_k = 0;
            double best_ang = 1e9;
            const auto& u0 = sm.u_gt[0];
            for (int k = 0; k < (int)slots.size(); ++k) {
                double dot = slots[k].u[0]*u0[0] + slots[k].u[1]*u0[1];
                dot = std::max(-1.0, std::min(1.0, dot));
                double ang = std::acos(dot) * 180.0 / PI;
                if (ang < best_ang) {
                    best_ang = ang;
                    best_k = k;
                }
            }
            pred_a = slots[best_k].a;
        } else if (!slots.empty()) {
            // fallback: максимум по s, якщо раптом немає u_gt
            int best = 0;
            for (int k = 1; k < (int)slots.size(); ++k)
                if (slots[k].s > slots[best].s) best = k;
            pred_a = slots[best].a;
        }

        double err = std::fabs(pred_a - gt_a);
        fa << i << "," << pred_a << "," << gt_a << "," << err << "\n";
        amp_pred.push_back(pred_a);
        amp_gt.push_back(gt_a);
        amp_err.push_back(err);
    }
    fa.close();

    // --- Побудова SVG ---
    {
        ofstream svg("amplitude_compare.svg");
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='800' height='420' viewBox='0 0 800 420'>\n";
        svg << "<rect x='0' y='0' width='800' height='400' fill='white'/>\n";
        svg << "<text x='10' y='20' font-size='14'>Amplitude Comparison</text>\n";
        int N = amp_pred.size();
        double maxA = 0.0;
        double minA = 0.0;
        if (!amp_gt.empty() && !amp_pred.empty()) {
            maxA = std::max(*std::max_element(amp_gt.begin(), amp_gt.end()),
                            *std::max_element(amp_pred.begin(), amp_pred.end()));
        }
        double rangeA = maxA - minA;
        if (rangeA <= 0.0) rangeA = 1.0;
        double scaleY = 300.0 / rangeA;
        double stepX = 780.0 / std::max(1, N - 1);

        // осі
        svg << "<line x1='10' y1='380' x2='790' y2='380' stroke='black' stroke-width='1'/>\n";
        svg << "<line x1='10' y1='80' x2='10'  y2='380' stroke='black' stroke-width='1'/>\n";

        // тік-марки та підписи по Y: 0, середина, максимум
        svg << "<text x='12' y='380' font-size='10'>0</text>\n";
        double midA = minA + 0.5 * rangeA;
        double y_mid = 380 - (midA - minA) * scaleY;
        double y_max = 380 - (maxA - minA) * scaleY;
        svg << "<text x='12' y='"<< y_mid <<"' font-size='10'>"<< fmt(midA,3) <<"</text>\n";
        svg << "<text x='12' y='"<< y_max <<"' font-size='10'>"<< fmt(maxA,3) <<"</text>\n";

        // X: індекс семплу (0 .. N-1)
        svg << "<text x='10' y='395' font-size='10'>0</text>\n";
        if (N > 1) {
            svg << "<text x='"<< (10 + stepX*(N-1) - 10) <<"' y='395' font-size='10'>"<< (N-1) <<"</text>\n";
        }
        svg << "<text x='390' y='410' font-size='12'>Sample index</text>\n";
        svg << "<text x='-160' y='20' font-size='12' transform='rotate(-90)'>Amplitude (loudness)</text>\n";

        // ground truth (blue)
        svg << "<polyline fill='none' stroke='blue' stroke-width='1' points='";
        for (int i = 0; i < N; ++i) {
            double x = 10 + stepX * i;
            double y = 380 - (amp_gt[i] - minA) * scaleY;
            svg << x << "," << y << " ";
        }
        svg << "'/>\n";
        // predicted (red)
        svg << "<polyline fill='none' stroke='red' stroke-width='1' points='";
        for (int i = 0; i < N; ++i) {
            double x = 10 + stepX * i;
            double y = 380 - (amp_pred[i] - minA) * scaleY;
            svg << x << "," << y << " ";
        }
        svg << "'/>\n";
        // errors (gray bars)
        svg << "<polyline fill='none' stroke='gray' stroke-width='0.5' points='";
        for (int i = 0; i < N; ++i) {
            double x = 10 + stepX * i;
            double y = 380 - (amp_err[i] - minA) * scaleY;
            svg << x << "," << y << " ";
        }
        svg << "'/>\n";
        svg << "</svg>\n";
    }

    // --- Короткі метрики амплітуд ---
    double mae=0.0, mse=0.0;
    for(double e: amp_err){ mae += e; mse += e*e; }
    int Namp = (int)amp_err.size();
    if(Namp>0){ mae/=Namp; mse/=Namp; }
    double rmse = sqrt(mse);
    cerr << "[AMP] MAE=" << fmt(mae,6) << "  RMSE=" << fmt(rmse,6) << "\n";

    // --- Scatter plot: a_gt vs a_pred ---
    if(!amp_pred.empty()){
        // спільний діапазон для GT і предикта
        double minA = amp_gt[0], maxA = amp_gt[0];
        for(size_t i=0;i<amp_gt.size();++i){
            minA = min(minA, amp_gt[i]);
            maxA = max(maxA, amp_gt[i]);
        }
        for(size_t i=0;i<amp_pred.size();++i){
            minA = min(minA, amp_pred[i]);
            maxA = max(maxA, amp_pred[i]);
        }
        if(!(maxA > minA)){
            // вироджений випадок – трохи розсунемо діапазон
            minA -= 0.5;
            maxA += 0.5;
        }

        const int W=800, H=420, L=60, R=20, T=30, B=50;
        double plotW = W - L - R;
        double plotH = H - T - B;

        ofstream svg("amplitude_scatter.svg");
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
            <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
        svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
        svg << "<text x='"<<L<<"' y='"<<T-8<<"' font-size='14'>Amplitude Scatter: GT vs Pred</text>\n";

        // осі
        svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)
            <<"' stroke='black' stroke-width='1'/>\n";
        svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)
            <<"' stroke='black' stroke-width='1'/>\n";

        // підписи осей
        svg << "<text x='"<<(W/2-80)<<"' y='"<<(H-12)<<"' font-size='12'>GT amplitude (loudness)</text>\n";
        svg << "<text x='-"<<(H/2+20)<<"' y='20' transform='rotate(-90)' font-size='12'>Predicted amplitude (loudness)</text>\n";

        // тики min/max по обох осях
        svg << "<text x='"<<L<<"' y='"<<(H-B+16)<<"' font-size='11'>"<<fmt(minA,3)<<"</text>\n";
        svg << "<text x='"<<(W-R-40)<<"' y='"<<(H-B+16)<<"' font-size='11'>"<<fmt(maxA,3)<<"</text>\n";
        svg << "<text x='"<<(L-40)<<"' y='"<<(H-B)<<"' font-size='11'>"<<fmt(minA,3)<<"</text>\n";
        svg << "<text x='"<<(L-40)<<"' y='"<<T+5<<"' font-size='11'>"<<fmt(maxA,3)<<"</text>\n";

        // діагональ y = x (ідеальний випадок a_pred = a_gt)
        double x1 = L;
        double y1 = H - B;          // (minA,minA)
        double x2 = W - R;
        double y2 = T;              // (maxA,maxA)
        svg << "<line x1='"<<x1<<"' y1='"<<y1<<"' x2='"<<x2<<"' y2='"<<y2
            <<"' stroke='gray' stroke-width='1' stroke-dasharray='4,4'/>\n";

        // точки (GT по X, Pred по Y)
        for(size_t i=0;i<amp_pred.size();++i){
            double gx = amp_gt[i];
            double py = amp_pred[i];
            double tx = L + (gx - minA) * plotW / (maxA - minA);
            double ty = (H-B) - (py - minA) * plotH / (maxA - minA);
            svg << "<circle cx='"<<tx<<"' cy='"<<ty<<"' r='2' fill='rgba(0,0,255,0.5)' stroke='none'/>\n";
        }

        // легенда
        svg << "<rect x='"<<(W-R-180)<<"' y='"<<T<<"' width='170' height='36' fill='white' stroke='gray'/>\n";
        svg << "<line x1='"<<(W-R-170)<<"' y1='"<<(T+12)<<"' x2='"<<(W-R-150)
            <<"' y2='"<<(T+12)<<"' stroke='gray' stroke-dasharray='4,4'/>\n";
        svg << "<text x='"<<(W-R-145)<<"' y='"<<(T+16)<<"' font-size='11'>y = x (perfect)</text>\n";
        svg << "<circle cx='"<<(W-R-160)<<"' cy='"<<(T+26)
            <<"' r='3' fill='rgba(0,0,255,0.5)' stroke='none'/>\n";
        svg << "<text x='"<<(W-R-145)<<"' y='"<<(T+30)<<"' font-size='11'>samples</text>\n";

        svg << "</svg>\n";
    }

    // --- 2D histogram (heatmap) a_gt vs a_pred ---
    if(!amp_pred.empty()){
        double minA = amp_gt[0], maxA = amp_gt[0];
        for(size_t i=0;i<amp_gt.size();++i){
            minA = min(minA, amp_gt[i]);
            maxA = max(maxA, amp_gt[i]);
        }
        for(size_t i=0;i<amp_pred.size();++i){
            minA = min(minA, amp_pred[i]);
            maxA = max(maxA, amp_pred[i]);
        }
        if(!(maxA > minA)){
            minA -= 0.5;
            maxA += 0.5;
        }

        const int BX=40, BY=40;
        vector<int> H2(BX*BY, 0);
        double range = maxA - minA;
        for(size_t i=0;i<amp_pred.size();++i){
            double gx = amp_gt[i];
            double py = amp_pred[i];
            int ix = (int)floor((gx - minA)/range * BX);
            int iy = (int)floor((py - minA)/range * BY);
            if(ix<0) ix=0; if(ix>=BX) ix=BX-1;
            if(iy<0) iy=0; if(iy>=BY) iy=BY-1;
            H2[iy*BX + ix]++;
        }

        int hmax2 = 0;
        for(int v: H2) hmax2 = max(hmax2, v);
        if(hmax2 <= 0) hmax2 = 1;

        const int W=800, H=420, L=60, R=60, T=30, B=50;
        double plotW = W - L - R;
        double plotH = H - T - B;
        double cellW = plotW / BX;
        double cellH = plotH / BY;

        ofstream svg("amplitude_scatter_hist2d.svg");
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
            <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
        svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
        svg << "<text x='"<<L<<"' y='"<<T-8<<"' font-size='14'>Amplitude 2D Histogram</text>\n";

        // осі
        svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)
            <<"' stroke='black' stroke-width='1'/>\n";
        svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)
            <<"' stroke='black' stroke-width='1'/>\n";
        svg << "<text x='"<<(W/2-80)<<"' y='"<<(H-12)<<"' font-size='12'>GT amplitude (loudness)</text>\n";
        svg << "<text x='-"<<(H/2+20)<<"' y='20' transform='rotate(-90)' font-size='12'>Predicted amplitude (loudness)</text>\n";

        // тики min/max
        svg << "<text x='"<<L<<"' y='"<<(H-B+16)<<"' font-size='11'>"<<fmt(minA,3)<<"</text>\n";
        svg << "<text x='"<<(W-R-40)<<"' y='"<<(H-B+16)<<"' font-size='11'>"<<fmt(maxA,3)<<"</text>\n";
        svg << "<text x='"<<(L-40)<<"' y='"<<(H-B)<<"' font-size='11'>"<<fmt(minA,3)<<"</text>\n";
        svg << "<text x='"<<(L-40)<<"' y='"<<T+5<<"' font-size='11'>"<<fmt(maxA,3)<<"</text>\n";

        // комірки heatmap
        for(int iy=0; iy<BY; ++iy){
            for(int ix=0; ix<BX; ++ix){
                int v = H2[iy*BX + ix];
                if(v<=0) continue;
                double x = L + ix * cellW;
                double y = T + (BY-1-iy) * cellH;
                int col = (int)llround(255.0 * v / (double)hmax2);
                if(col<0) col=0; if(col>255) col=255;
                svg << "<rect x='"<<x<<"' y='"<<y<<"' width='"<<(cellW+0.5)
                    <<"' height='"<<(cellH+0.5)
                    <<"' fill='rgb(0,0,"<<col<<")' stroke='none'/>\n";
            }
        }

        // легенда (colorbar праворуч)
        double lx = W - R + 10;
        double ly = T;
        double lh = plotH;
        int steps = 40;
        for(int s=0; s<steps; ++s){
            double f = (double)s/(steps-1);
            int col = (int)llround(255.0 * f);
            double yy = ly + lh - f*lh;
            svg << "<rect x='"<<lx<<"' y='"<<yy
                <<"' width='15' height='"<<(lh/steps+0.5)
                <<"' fill='rgb(0,0,"<<col<<")' stroke='none'/>\n";
        }
        svg << "<rect x='"<<lx<<"' y='"<<ly-2
            <<"' width='40' height='"<<(lh+4)
            <<"' fill='none' stroke='gray' stroke-width='0.5'/>\n";
        svg << "<text x='"<<(lx+22)<<"' y='"<<(ly+10)
            <<"' font-size='11'>Count</text>\n";
        svg << "<text x='"<<(lx+22)<<"' y='"<<(ly+22)
            <<"' font-size='11'>max="<<hmax2<<"</text>\n";

        svg << "</svg>\n";
    }

    // --- Гістограма похибок амплітуди ---
    const int BINS = 40;
    double e_min = 0.0;
    double e_max = 0.0;
    for(double e: amp_err) e_max = max(e_max, e);
    double bw = (e_max - e_min) / max(1, BINS); // ширина біну
    if(bw <= 0) bw = 1.0 / BINS;

    vector<int> hist(BINS, 0);
    for(double e: amp_err){
        int b = (int)floor((e - e_min) / bw);
        if(b < 0) b = 0;
        if(b >= BINS) b = BINS-1;
        hist[b]++;
    }

    // CSV з гістограмою
    {
        ofstream fh("amplitude_error_hist.csv");
        fh << "bin_left,bin_right,count\n";
        for(int b=0;b<BINS;b++){
            double l = e_min + b*bw;
            double r = l + bw;
            fh << l << "," << r << "," << hist[b] << "\n";
        }
    }

    // SVG-гістограма
    {
        int W=800, H=420, L=60, R=20, T=30, B=50;
        double plotW = W - L - R;
        double plotH = H - T - B;
        int hmax = 1;
        for(int c: hist) hmax = max(hmax, c);
        ofstream svg("amplitude_error_hist.svg");
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
            <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
        svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
        svg << "<text x='"<<L<<"' y='"<<T-8<<"' font-size='14'>Amplitude Error Histogram</text>\n";
        // осі
        svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)
            <<"' stroke='black' stroke-width='1'/>\n";
        svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)
            <<"' stroke='black' stroke-width='1'/>\n";
        // підписи за X (мін/макс)
        svg << "<text x='"<<L<<"' y='"<<(H-B+18)<<"' font-size='12'>0</text>\n";
        svg << "<text x='"<<(W-R-40)<<"' y='"<<(H-B+18)<<"' font-size='12'>"<<fmt(e_max,3)<<"</text>\n";
        svg << "<text x='"<<(W/2-80)<<"' y='"<<(H-10)<<"' font-size='12'>|a_pred - a_gt|</text>\n";
        svg << "<text x='-"<<(H/2+20)<<"' y='15' transform='rotate(-90)' font-size='12'>Count</text>\n";
        // стовпчики
        double barW = plotW / BINS;
        for(int b=0;b<BINS;b++){
            double x = L + b*barW + 1;
            double h = (hmax>0? (hist[b]*plotH)/hmax : 0.0);
            double y = (H - B) - h;
            svg << "<rect x='"<<x<<"' y='"<<y<<"' width='"<<(barW-2)
                <<"' height='"<<h<<"' fill='lightgray' stroke='gray' stroke-width='0.5'/>\n";
        }
        // підписи MAE/RMSE
        svg << "<text x='"<<(W-R-200)<<"' y='"<<(T+16)<<"' font-size='12'>MAE="<<fmt(mae,4)<<"</text>\n";
        svg << "<text x='"<<(W-R-200)<<"' y='"<<(T+32)<<"' font-size='12'>RMSE="<<fmt(rmse,4)<<"</text>\n";
        svg << "</svg>\n";
    }

    // ================================================================
    //  Азимути: серія помилок і гістограма; підписи осей; без CTM, якщо його немає
    // ================================================================
    ofstream faz("azimuth_errors.csv");
    // Колонки: i, az_gt_deg, az_mlp_deg, az_gcc_deg, err_mlp_deg, err_gcc_deg
    faz << "i,az_gt,az_mlp,az_gcc,err_mlp_deg,err_gcc_deg\n";
    vector<double> err_mlp_deg, err_gcc_deg, az_gt_deg, az_mlp_deg, az_gcc_deg;
    vector<int>    mlp_slot_id;   // щоб розфарбувати точки по слотах
    vector<float>  mlp_slot_s;    // confidence для кожної точки (паралельно до az_* масивів)
    err_mlp_deg.reserve(Dval.items.size());
    err_gcc_deg.reserve(Dval.items.size());
    mlp_slot_s.reserve(Dval.items.size());
    for(size_t i=0;i<Dval.items.size();++i){
        const auto& sm = Dval.items[i];
        // GT
        double az_gt = angle_from_unit({ sm.u_gt[0][0], sm.u_gt[0][1] }) * 180.0 / PI;
        //// MLP (multi-head safe → беремо найвпевненішу голову)
        //array<float,2> um = net.forward_best(sm.feat.x, A.slots);
        //double az_mlp = atan2(um[1], um[0]) * 180.0 / PI;
        
        // GCC-PHAT
        double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], A.nfft, A.fs);
        double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], A.nfft, A.fs);
        double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], A.nfft, A.fs);
        auto u_gcc = direction_from_taus( MicGeom::equilateral(A.d), 343.0, tau12, tau13, tau23 );
        double az_gcc = atan2(u_gcc[1], u_gcc[0]) * 180.0 / PI;
        // Помилки (мінімальна різниця кутів на колі)
        //double e_mlp = ang_diff_deg(az_mlp, az_gt);
        double e_gcc = ang_diff_deg(az_gcc, az_gt);

        // MLP: беремо всі слоти і фільтруємо по порогу
        auto slots = net.forward_slots(sm.feat.x, A.slots);
        bool any_slot_drawn = false;
        for (size_t k = 0; k < slots.size(); ++k) {
            const auto& sl = slots[k];
            if (sl.s < A.th_s) continue;               // пропускаємо слабкі
            double az_mlp = atan2(sl.u[1], sl.u[0]) * 180.0 / PI;
            double e_mlp  = ang_diff_deg(az_mlp, az_gt);

            // для цього ж GT пишемо окрему точку
            az_gt_deg.push_back(az_gt);
            az_mlp_deg.push_back(az_mlp);
            az_gcc_deg.push_back(az_gcc);
            err_mlp_deg.push_back(e_mlp);
            err_gcc_deg.push_back(e_gcc);
            mlp_slot_id.push_back((int)k);   // запам’ятали, з якого це слоту
            mlp_slot_s.push_back(sl.s);       // і яка була впевненість

            faz << i << "," << az_gt << "," << az_mlp
                << "," << az_gcc << "," << e_mlp << "," << e_gcc << "\n";

            any_slot_drawn = true;
        }
        // якщо жоден слот не пройшов поріг — НЕ додаємо “порожній” вивід (джерел може бути менше ніж голів).
        // У CSV позначимо пропуск як NaN, щоб не псувати візуалізації.
        if (!any_slot_drawn) {
            faz << i << "," << az_gt << "," << "nan" << "," << az_gcc << "," << "nan" << "," << e_gcc << "\n";
        }

        // Збір
        //az_gt_deg.push_back(az_gt);
        //az_mlp_deg.push_back(az_mlp);
        /*az_gcc_deg.push_back(az_gcc);
        err_mlp_deg.push_back(e_mlp);
        err_gcc_deg.push_back(e_gcc);*/
        //faz << i << "," << az_gt << "," << az_mlp << "," << az_gcc << "," << e_mlp << "," << e_gcc << "\n";
    }
    faz.close();

    // --- Серія помилок (по індексу) ---
    {
        const int W = 800, H = 400;
        const int L = 60, T = 30, R = 20, B = 50;

        std::ofstream svg("azimuth_error_series.svg");
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"'>\n";
        svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
        svg << "<text x='"<<L<<"' y='20' font-size='14'>Azimuth error series (deg)</text>\n";

        svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)<<"' stroke='black'/>\n";
        svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)<<"' stroke='black'/>\n";

        auto normX_s = [&](double i){ return L + (W-L-R) * (i / std::max(1.0, (double)err_mlp_deg.size()-1)); };
        auto normY_s = [&](double e){ return (H-B) - (H-T-B) * (e / 90.0); }; // припустимо, максимум 90°

        // X: кожні 500
        for (size_t i = 0; i < err_mlp_deg.size(); i += 500) {
            double x = normX_s(i);
            svg << "<line x1='"<<x<<"' y1='"<<(H-B)<<"' x2='"<<x<<"' y2='"<<(H-B+5)
                <<"' stroke='black' stroke-width='0.5'/>\n";
            svg << "<text x='"<<(x-10)<<"' y='"<<(H-B+18)<<"' font-size='10'>"<<i<<"</text>\n";
        }
        // Y: кожні 10°
        for (double e = 0; e <= 90.0; e += 10.0) {
            double y = normY_s(e);
            svg << "<line x1='"<<L<<"' y1='"<<y<<"' x2='"<<(L-5)<<"' y2='"<<y
                <<"' stroke='black' stroke-width='0.5'/>\n";
            svg << "<text x='"<<(L-30)<<"' y='"<<(y+3)<<"' font-size='10'>"<<e<<"</text>\n";
        }

        // сама лінія
        svg << "<polyline fill='none' stroke='red' stroke-width='1' points='";
        for (size_t i = 0; i < err_mlp_deg.size(); ++i) {
            double x = normX_s(i);
            double y = normY_s(err_mlp_deg[i]);
            svg << x << "," << y << " ";
        }
        svg << "'/>\n";

        svg << "</svg>\n";
    }

    // --- Гістограма помилок азимутів ---
    {
        // Об'єднаємо лінійки; окремі гістограми теж можна зробити за потреби
        auto make_hist = [](const vector<double>& v, int BINS, double& emax, vector<int>& H, double& bw){
            double e_min=0.0; emax=0.0; for(double e: v) emax=max(emax,e);
            if(emax < 1e-12) emax=1.0;
            bw=(emax-e_min)/max(1,BINS);
            H.assign(BINS,0);
            for(double e: v){
                int b=(int)floor((e-e_min)/bw);
                if(b<0) b=0; if(b>=BINS) b=BINS-1; H[b]++;
            }
            return;
        };
        const int BINS=40; double emax_m, emax_g, bw_m, bw_g; vector<int> Hm,Hg;
        make_hist(err_mlp_deg,BINS,emax_m,Hm,bw_m);
        make_hist(err_gcc_deg,BINS,emax_g,Hg,bw_g);
        // SVG
        const int W=900, H=420, L=60, R=20, T=30, B=50;
        ofstream svg("azimuth_error_hist.svg");
        svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H<<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
        svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
        svg << "<text x='"<<L<<"' y='"<<T-8<<"' font-size='14'>Azimuth Error Histogram</text>\n";
        int hmax=1; for(int c: Hm) hmax=max(hmax,c); for(int c: Hg) hmax=max(hmax,c);
        double plotW=W-L-R, plotH=H-T-B;
        // осі
        svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)<<"' stroke='black'/>\n";
        svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)<<"' stroke='black'/>\n";
        svg << "<text x='"<<(W/2-60)<<"' y='"<<(H-12)<<"' font-size='12'>|Δaz|, deg</text>\n";
        svg << "<text x='-"<<(H/2)<<"' y='15' transform='rotate(-90)' font-size='12'>Count</text>\n";
        // стовпчики MLP (напівпрозорі)
        double barW = plotW/BINS;
        for(int b=0;b<BINS;b++){
            double x = L + b*barW + 1;
            double h = (double)Hm[b]*plotH/hmax;
            double y = (H-B) - h;
            svg << "<rect x='"<<x<<"' y='"<<y<<"' width='"<<(barW-2)
                <<"' height='"<<h<<"' fill='rgba(255,0,0,0.35)' stroke='red' stroke-width='0.5'/>\n";
        }
        // стовпчики GCC (зміщені на пів-бара)
        for(int b=0;b<BINS;b++){
            double x = L + b*barW + 1 + 0.5*barW;
            double h = (double)Hg[b]*plotH/hmax;
            double y = (H-B) - h;
            svg << "<rect x='"<<x<<"' y='"<<y<<"' width='"<<(barW-2)
                <<"' height='"<<h<<"' fill='rgba(0,0,255,0.35)' stroke='blue' stroke-width='0.5'/>\n";
        }
        // легенда
        svg << "<rect x='"<<(W-R-200)<<"' y='"<<T<<"' width='190' height='38' fill='white' stroke='gray'/>\n";
        svg << "<rect x='"<<(W-R-190)<<"' y='"<<(T+6)<<"' width='20' height='10' fill='rgba(255,0,0,0.35)' stroke='red'/>\n";
        svg << "<text x='"<<(W-R-165)<<"' y='"<<(T+15)<<"' font-size='12'>MLP</text>\n";
        svg << "<rect x='"<<(W-R-190)<<"' y='"<<(T+22)<<"' width='20' height='10' fill='rgba(0,0,255,0.35)' stroke='blue'/>\n";
        svg << "<text x='"<<(W-R-165)<<"' y='"<<(T+31)<<"' font-size='12'>GCC-PHAT</text>\n";
        svg << "</svg>\n";
    }

    // --- Візуалізація: Scatter і 2D histogram для азимутів ---
    {
        const int W = 800, H = 400, L = 60, R = 20, T = 30, B = 50;
        double range_min = -180.0, range_max = 180.0;
        auto normX = [&](double v){ return L + (W - L - R) * (v - range_min) / (range_max - range_min); };
        auto normY = [&](double v){ return (H - B) - (H - T - B) * (v - range_min) / (range_max - range_min); };

        // маленький хелпер для відміток осей у SVG
        // xmin/xmax, ymin/ymax — діапазони даних
        auto draw_axis_ticks = [](std::ofstream& svg,
                                  double xmin, double xmax,
                                  double ymin, double ymax,
                                  int W, int H, int L, int T, int R, int B)
        {
            // X-ticks
            const int nx = 10;
            for (int i = 0; i <= nx; ++i) {
                double vx = xmin + (xmax - xmin) * i / nx;
                int x = L + (int)std::lround((W - L - R) * (vx - xmin) / (xmax - xmin));
                svg << "<line x1='" << x << "' y1='" << (H - B)
                    << "' x2='" << x << "' y2='" << (H - B + 4)
                    << "' stroke='black' stroke-width='0.5'/>\n";
                svg << "<text x='" << (x - 8) << "' y='" << (H - B + 16)
                    << "' font-size='10'>" << fmt(vx, 0) << "</text>\n";
            }
            // Y-ticks
            const int ny = 8;
            for (int i = 0; i <= ny; ++i) {
                double vy = ymin + (ymax - ymin) * i / ny;
                int y = T + (int)std::lround((H - T - B) * (1.0 - (vy - ymin) / (ymax - ymin)));
                svg << "<line x1='" << (L - 4) << "' y1='" << y
                    << "' x2='" << L << "' y2='" << y
                    << "' stroke='black' stroke-width='0.5'/>\n";
                svg << "<text x='" << (L - 35) << "' y='" << (y + 3)
                    << "' font-size='10'>" << fmt(vy, 0) << "</text>\n";
            }
        };

        // ==== Scatter: GT vs MLP ====
        {
            std::ofstream svg("azimuth_scatter_mlp.svg");
            svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
                <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
            svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
            // Title: bigger + centered
            svg << "<text x='"<<(W/2)<<"' y='20' font-size='18' font-weight='bold' text-anchor='middle'>"
                << "Azimuth: Ground Truth vs MLP" << "</text>\n";

            // осі
            svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)
                <<"' stroke='black'/>\n";
            svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)
                <<"' stroke='black'/>\n";

            // мітки кожні 30°
            // draw_axis_ticks очікує xmin/xmax і ymin/ymax, а не готові normX/normY
            draw_axis_ticks(svg,
                            range_min, range_max,   // xmin, xmax
                            range_min, range_max,   // ymin, ymax (той самий діапазон, бо по діагоналі)
                            W, H, L, T, R, B);

            // підписи осей
            svg << "<text x='"<<(W/2-60)<<"' y='"<<(H-10)
                <<"' font-size='12'>Ground Truth azimuth (deg)</text>\n";
            svg << "<text x='-"<<(H/2)<<"' y='15' transform='rotate(-90)' font-size='12'>MLP azimuth (deg)</text>\n";

            // діагональ
            svg << "<line x1='"<<normX(range_min)<<"' y1='"<<normY(range_min)
                <<"' x2='"<<normX(range_max)<<"' y2='"<<normY(range_max)
                <<"' stroke='gray' stroke-dasharray='4,2'/>\n";

            // точки
            // 1) відсікаємо порожні/невпевнені слоти: у масивах вони мають бути вже відфільтровані по A.th_s
            // 2) прозорість залежить від confidence (чим менша s — тим прозоріше)
            auto clamp01 = [](double v){ return std::max(0.0, std::min(1.0, v)); };
            size_t n = std::min(az_gt_deg.size(), az_mlp_deg.size());
            for (size_t i = 0; i < n; ++i) {
                double x = normX(az_gt_deg[i]);
                double y = normY(az_mlp_deg[i]);
                int sid = (i < mlp_slot_id.size()) ? mlp_slot_id[i] : 0;
                const char* col = "red";
                if (sid == 1) col = "blue";
                else if (sid == 2) col = "green";
                else if (sid >= 3) col = "purple";

                // confidence для кожної точки (зберігаємо паралельно при формуванні az_* масивів)
                double s = 1.0;
                if (i < mlp_slot_s.size()) s = (double)mlp_slot_s[i];
                // map: s=A.th_s -> ~0.15, s=1.0 -> 1.0
                double a = 0.15 + 0.85 * clamp01((s - (double)A.th_s) / std::max(1e-9, (1.0 - (double)A.th_s)));

                svg << "<circle cx='"<<x<<"' cy='"<<y<<"' r='1.3' fill='"<<col
                    <<"' fill-opacity='"<<fmt(a,3)<<"'/>\n";
            }

            // легенда
            svg << "<rect x='"<<(W-180)<<"' y='"<<(T+5)
                <<"' width='160' height='60' fill='white' stroke='gray'/>\n";
            svg << "<circle cx='"<<(W-165)<<"' cy='"<<(T+20)
                <<"' r='3' fill='red'/><text x='"<<(W-150)<<"' y='"<<(T+25)
                <<"' font-size='11'>slot 0</text>\n";
            svg << "<circle cx='"<<(W-165)<<"' cy='"<<(T+35)
                <<"' r='3' fill='blue'/><text x='"<<(W-150)<<"' y='"<<(T+40)
                <<"' font-size='11'>slot 1</text>\n";
            svg << "<circle cx='"<<(W-165)<<"' cy='"<<(T+50)
                <<"' r='3' fill='green'/><text x='"<<(W-150)<<"' y='"<<(T+55)
                <<"' font-size='11'>slot 2</text>\n";

            svg << "</svg>\n";
        }

        // ==== Scatter: GT vs GCC ====
        {
            std::ofstream svg("azimuth_scatter_gcc.svg");
            svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
                <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
            svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
            svg << "<text x='"<<L<<"' y='20' font-size='14'>Azimuth: Ground Truth vs GCC-PHAT</text>\n";

            svg << "<line x1='"<<L<<"' y1='"<<(H-B)<<"' x2='"<<(W-R)<<"' y2='"<<(H-B)
                <<"' stroke='black'/>\n";
            svg << "<line x1='"<<L<<"' y1='"<<T<<"' x2='"<<L<<"' y2='"<<(H-B)
                <<"' stroke='black'/>\n";

            draw_axis_ticks(svg,
                            range_min, range_max,
                            range_min, range_max,
                            W, H, L, T, R, B);

            svg << "<text x='"<<(W/2-60)<<"' y='"<<(H-10)
                <<"' font-size='12'>Ground Truth azimuth (deg)</text>\n";
            svg << "<text x='-"<<(H/2)<<"' y='15' transform='rotate(-90)' font-size='12'>GCC-PHAT azimuth (deg)</text>\n";

            svg << "<line x1='"<<normX(range_min)<<"' y1='"<<normY(range_min)
                <<"' x2='"<<normX(range_max)<<"' y2='"<<normY(range_max)
                <<"' stroke='gray' stroke-dasharray='4,2'/>\n";

            for (size_t i=0; i<az_gt_deg.size(); ++i) {
                double x = normX(az_gt_deg[i]);
                double y = normY(az_gcc_deg[i]);
                svg << "<circle cx='"<<x<<"' cy='"<<y<<"' r='1.2' fill='blue' fill-opacity='0.5'/>\n";
            }

            svg << "</svg>\n";
        }

        // ==== 2D Histogram: GT vs MLP ====
        {
            const int bins = 72;
            vector<vector<int>> hist(bins, vector<int>(bins, 0));
            for(size_t i=0;i<az_gt_deg.size();++i){
                int xi = (int)((az_gt_deg[i]-range_min)/(range_max-range_min)*bins);
                int yi = (int)((az_mlp_deg[i]-range_min)/(range_max-range_min)*bins);
                if(xi>=0 && xi<bins && yi>=0 && yi<bins) hist[yi][xi]++;
            }
            int hmax=1; for(auto& r:hist) for(int v:r) hmax=max(hmax,v);

            ofstream svg("azimuth_hist2d_mlp.svg");
            svg << "<svg xmlns='http://www.w3.org/2000/svg' width='"<<W<<"' height='"<<H
                <<"' viewBox='0 0 "<<W<<" "<<H<<"'>\n";
            svg << "<rect x='0' y='0' width='"<<W<<"' height='"<<H<<"' fill='white'/>\n";
            svg << "<text x='"<<L<<"' y='20' font-size='14'>2D Histogram: GT vs MLP Azimuth</text>\n";
            for(int yi=0; yi<bins; ++yi){
                for(int xi=0; xi<bins; ++xi){
                    int v = hist[yi][xi];
                    if(v==0) continue;
                    double x0 = L + (W - L - R) * xi / (double)bins;
                    double y0 = (H - B) - (H - T - B) * (yi+1) / (double)bins;
                    double w  = (W - L - R) / (double)bins;
                    double h  = (H - T - B) / (double)bins;
                    double f = (double)v / hmax;
                    int c = (int)(255 * (1.0 - f));
                    svg << "<rect x='"<<x0<<"' y='"<<y0<<"' width='"<<w
                        <<"' height='"<<h<<"' fill='rgb("<<c<<","<<c<<",0)' fill-opacity='"
                        <<(0.2+0.8*f)<<"'/>\n";
                }
            }
            svg << "<text x='"<<(W/2-50)<<"' y='"<<(H-10)<<"' font-size='12'>Ground Truth (deg)</text>\n";
            svg << "<text x='-"<<(H/2)<<"' y='15' transform='rotate(-90)' font-size='12'>Predicted MLP (deg)</text>\n";
            svg << "</svg>\n";
        }
    }

    // Стрес-тести (опціонально, на вже натренованій моделі)
    if (A.stress_tests && A.multihead){
        run_stress_tests(A, net, geom, F, S);
    }

    // Final quick report
    // Also compute average inference time for MLP vs GCC on val
    {
        int Ntest = min(2000, (int)Dval.items.size());
        Timer t1;
        for(int i=0;i<Ntest;i++){ auto y=net.forward(Dval.items[i].feat.x); (void)y; }
        double mlp_t = t1.sec()/max(1,Ntest);

        double ctm_t=0.0;
        if(A.compare){
            Timer tctm;
            for(int i=0;i<Ntest;i++){ auto y=ctm.forward(Dval.items[i].feat.x); (void)y; }
            ctm_t = tctm.sec()/max(1,Ntest);
        }

        Timer t2;
        for(int i=0;i<Ntest;i++){
            const auto& sm = Dval.items[i];
            double tau12 = gcc_phat_tau(sm.sig[0], sm.sig[1], F.nfft, F.fs);
            double tau13 = gcc_phat_tau(sm.sig[0], sm.sig[2], F.nfft, F.fs);
            double tau23 = gcc_phat_tau(sm.sig[1], sm.sig[2], F.nfft, F.fs);
            auto ug = direction_from_taus(geom, S.c, tau12, tau13, tau23);
            (void)ug;
        }
        double gcc_t = t2.sec()/max(1,Ntest);
        cerr<<fixed<<setprecision(6)
            <<"[SPEED] per-sample: MLP="<<mlp_t*1e3<<" ms"
            <<(A.compare? (", CTM="+to_string(ctm_t*1e3)+" ms") : "")
            <<", GCC="<<gcc_t*1e3<<" ms (nfft="<<F.nfft<<")\n";
    }
    return 0;
}
