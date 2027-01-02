// CPU screening engine. Final reported portfolios are executed by the original Python Account.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <numeric>
using namespace std;
#ifdef _WIN32
#define EXTERN extern "C" __declspec(dllexport)
#else
#define EXTERN extern "C"
#endif
static double lot(double value,double price,bool star) {
    if(price<=0. || value<=0.)return 0.;
    double u=value/price;
    double q=star ? (u>=200. ? floor(u+1e-7) : 0.) : 100.*floor(u/100.+1e-8);
    return min(value,price*q);
}
struct Port {
    int n=0;
    vector<double> x,cur,beta,w,cap,d;
    vector<int> names;
    double cb,cs,target,gamma;
    Port(int n0):x(n0),cur(n0),beta(n0),w(n0),cap(n0),d(n0),names(n0){}
    // A capped asymmetric soft-thresholding projection. One price of beta risk.
    double project(double z,double &slope,double budget=1.) {
        double lo=1e20,hi=-1e20;
        for(int k=0;k<n;++k){
            const double y=x[k]-beta[k]*z;
            lo=min(lo,y-cb-d[k]*(cap[k]-cur[k]));
            hi=max(hi,y+cs+d[k]*cur[k]);
        }
        double nu=(lo+hi)*.5;
        for(int it=0;it<90;++it){
            double sum=0.,m=0.,s=0.,t=0.,b=0.;
            for(int k=0;k<n;++k){
                const double f=beta[k];
                const double u=x[k]-f*z-nu;
                const double raw=cur[k]+(max(u-cb,0.)+min(u+cs,0.))/d[k];
                double v=min(max(raw,0.),cap[k]);
                w[k]=v;sum+=v;b+=v*f;
                if(v>1.e-13&&v<cap[k]-1.e-13&&(u>cb||u< -cs)){
                    double j=1./d[k];m+=j;s+=f*j;t+=f*f*j;
                }
            }
            double g=sum-budget;
            if(abs(g)<6e-13){
                slope=m>0.?max(0.,t-s*s/m):0.;
                return b;
            }
            if(g>0.)lo=nu;else hi=nu;
            double a=m>0.?nu+g/m:hi;
            nu=(a>lo+1.e-17&&a<hi-1.e-17&&it<28)?a:.5*(lo+hi);
        }
        return -1e8;
    }
    double solve(double budget=1.){
        double lo=-10.*gamma-1e-8,hi=10.*gamma+1e-8,z=0.,slope;
        for(int it=0;it<90;++it){
            double b=project(z,slope,budget);
            if(b< -1e6)return b;
            double g=gamma*(b-target*budget)-z;
            if(abs(g)<5.e-13)return b;
            if(g>0.)lo=z;else hi=z;
            double a=z+g/(1.+gamma*slope);
            z=(a>lo+1.e-16&&a<hi-1.e-16&&it<28)?a:.5*(lo+hi);
        }
        return -1e8;
    }
};
// Tape order is overnight, intraday, cash distribution, raw open, close, can buy, can sell, eligible, beta.
// Params per day: gross beta target, reward std in bp, concentration, trading penalty,
// beta penalty, assumed costs multiplier, invested ratio. All scores arrive in z units.
EXTERN int simulate(int T,int N,int is_cn,const double* tape,const double* star,const double* events,
                    const double* z,const double* param,const double* ridge,double* out,
                    double fee,double tax) {
    Port a(N);
    vector<double> h(N,0.),buy(N),sell(N),dw(N);
    double cash=is_cn?1.e8:1.e7;
    for(int j=0;j<T;++j){
        const double *x=tape+9LL*N*j,*p=param+7*j;
        const double *ov=x,*it=x+N,*dist=x+2*N,*op=x+3*N,*cl=x+4*N,
                     *canbuy=x+5*N,*cansell=x+6*N,*ids=x+7*N,*beta=x+8*N;
        const double *u=z+j*N,*rg=ridge+j*N;
        double before=accumulate(h.begin(),h.end(),cash);
        a.n=0;a.target=p[0];a.gamma=p[4];a.cb=fee*p[5];a.cs=(fee+tax)*p[5];
        double ex=0.,budget=p[6];
        for(int l=0;l<N;++l){
            dw[l]=-h[l];
            if(ids[l]<.5){ex+=h[l]/before;continue;}
            int k=a.n++;
            a.names[k]=l;
            a.cur[k]=h[l]/before;
            a.cap[k]=max(.02,a.cur[k]);
            a.beta[k]=beta[l];
            a.d[k]=p[2]*rg[l]+p[3];
            a.x[k]=u[l]*p[1]*.0001-p[2]*rg[l]*a.cur[k];
        }
        double exposure=a.solve(budget);
        if(exposure< -1.e6)return j+1;
        double mult=1.;
        for(int rep=0;rep<6;++rep){
            double b=0.,s=ex;
            for(int k=0;k<a.n;++k){
                double v=mult*a.w[k]-a.cur[k];
                b+=max(v,0.);s+=max(-v,0.);
            }
            mult=1.-fee*b-(fee+tax)*s;
        }
        for(int k=0;k<a.n;++k){
            int l=a.names[k];
            dw[l]+=before*mult*a.w[k];
            if(abs(dw[l])<1.e-10*before)dw[l]=0.;
        }
        double cashadj=0.,open=cash,possible=0.,sold=0.,bought=0.;
        for(int l=0;l<N;++l){
            cashadj+=h[l]*dist[l];h[l]*=ov[l];open+=h[l];
            double want=min(h[l],max(-dw[l],0.)*ov[l]);
            double s=cansell[l]>.5?want:0.;
            if(is_cn&&want<h[l]-1.e-6)s=lot(s,op[l],star[l]>.5);
            sell[l]=s;sold+=s;
            double b=canbuy[l]>.5?max(dw[l],0.)*ov[l]:0.;
            possible+=b;buy[l]=b;
        }
        double funds=cash+sold*(1.-fee-tax);
        double factor=possible>0.?min(1.,max(0.,funds)/(possible*(1.+fee))):1.;
        for(int l=0;l<N;++l){
            double b=buy[l]*factor;
            if(is_cn)b=lot(b,op[l],star[l]>.5);
            bought+=b;h[l]=(h[l]+b-sell[l])*it[l];
        }
        cash=max(0.,funds-bought*(1.+fee)+cashadj);
        for(const double *q=events+33LL*j;q[0]>=0;q+=5){
            int old=(int)q[0],next=(int)q[1];
            if(h[old]<1e-5)continue;
            double shares=h[old]/q[4];h[old]=0;
            cash+=shares*q[3];
            if(next>=0)h[next]+=shares*q[2]*cl[next];
        }
        double after=accumulate(h.begin(),h.end(),cash);
        double *o=out+j*6;
        o[0]=after/before-1.;
        o[1]=(bought+sold)/open;
        o[2]=(fee*(bought+sold)+tax*sold)/before;
        o[3]=cash/after;
        o[4]=exposure;
        o[5]=sold/open;
        if(!isfinite(after)||after<=0.||cash< -1.e-6)return -j-1;
    }
    return 0;
}
