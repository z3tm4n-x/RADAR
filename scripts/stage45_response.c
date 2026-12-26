/* Step 4.5 only: independent, double-precision replay of the retained one-collision
   operator. Tables, including one-sided MF3 and optical depths, come from Python.
   No fast-math, approximated survival probabilities or extrapolated histograms. */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef const double *Vec;
typedef struct { int n; Vec x, y; } Curve;
typedef struct {
    Curve sigma, yield;
    Vec left;
    int n;
    Vec incident;
    Curve pdf[32];
} Product;
typedef struct {
    Vec z, w, depths, range, energy, opt, tau, sl, sr, dl, dr;
    double atoms, barn, max_reaction;
    int nd, nr, no, np;
    Product product[10];
} Tables;

/* The input is packed by stage45_native.py, not a file parser. */
static Curve curve(Vec *p) {
    int n = (int)*(*p)++;
    Curve c = {n, *p, *p+n};
    *p += 2*n;
    return c;
}
static void unpack(Tables *t, Vec p) {
    t->atoms=*p++; t->barn=*p++; t->max_reaction=*p++;
    t->z=p; p+=4; t->w=p; p+=4;
    t->nd=(int)*p++; t->depths=p; p+=t->nd;
    t->nr=(int)*p++; t->energy=p; p+=t->nr; t->range=p; p+=t->nr;
    t->no=(int)*p++; t->opt=p; p+=t->no; t->tau=p; p+=t->no;
    t->sl=p; p+=t->no-1; t->sr=p; p+=t->no-1;
    t->dl=p; p+=t->no-1; t->dr=p; p+=t->no-1;
    t->np=(int)*p++;
    for (int i=0;i<t->np;i++) {
        Product *a=t->product+i;
        a->sigma=curve(&p); a->left=p; p+=a->sigma.n;
        a->yield=curve(&p); a->n=(int)*p++; a->incident=p; p+=a->n;
        for (int j=0;j<a->n;j++) a->pdf[j]=curve(&p);
    }
}
static inline int lower(Vec x, int n, double v) {
    int l=0;
    while(l<n) { int m=(l+n)/2; if(x[m]<v) l=m+1; else n=m; }
    return l;
}
static inline double linear(Vec x, Vec y, int n, double v) {
    if(v<x[0] || v>x[n-1]) return NAN;
    if(v==x[0]) return y[0];
    if(v==x[n-1]) return y[n-1];
    int i=lower(x,n,v)-1;
    return y[i]+(v-x[i])/(x[i+1]-x[i])*(y[i+1]-y[i]);
}
static inline double range(const Tables *t, double e) {
    return linear(t->energy,t->range,t->nr,e);
}
static inline double energy(const Tables *t, double r) {
    return linear(t->range,t->energy,t->nr,r);
}
static inline double optical(const Tables *t, double e) {
    if(e<t->opt[0] || e>t->opt[t->no-1]) return NAN;
    int j=lower(t->opt,t->no,e);
    if(t->opt[j]==e) return t->tau[j];
    int i=j-1;
    double dx=e-t->opt[i], f=dx/(t->opt[j]-t->opt[i]);
    double s=t->sl[i], d=t->dl[i], b=s+f*(t->sr[i]-s), u=d+f*(t->dr[i]-d);
    double dd=u-d, q;
    if(fabs(dd)<=1.e-12*fmax(u,d)) q=dx*0.5*(s+b)/d;
    else {
        double c=(b-s)/dd;
        q=dx*(c+(s-c*d)/dd*log1p(dd/d));
    }
    return t->tau[i]+t->atoms*t->barn*q;
}
static inline double survive(const Tables *t, double lo, double hi, double residual) {
    double mid=0.5*(lo+hi), h=0.5*(hi-lo), sum=0;
    for(int j=0;j<4;j++) {
        double e=mid+h*t->z[j], out=energy(t,range(t,e)-residual);
        double dt=optical(t,e)-optical(t,out);
        sum+=h*t->w[j]*exp(dt<0?0:-dt);
    }
    return sum;
}

/* Linear combination of whole histograms. The threshold is right-continuous. */
typedef struct { Curve pdf; double coeff; } Term;
static int terms(const Tables *t, double e, Term *v, double *end) {
    int count=0;
    *end=0;
    for(int i=0;i<t->np;i++) {
        const Product *p=t->product+i;
        Curve s=p->sigma, y=p->yield;
        if(e<s.x[0] || e>s.x[s.n-1] || e<y.x[0] || e>y.x[y.n-1] ||
           e<p->incident[0] || e>p->incident[p->n-1]) continue;
        int j=lower(s.x,s.n,e);
        double xs=s.x[j]==e?s.y[j]:s.y[j-1]+
            (e-s.x[j-1])/(s.x[j]-s.x[j-1])*(p->left[j]-s.y[j-1]);
        if(xs<=0) continue;
        double c=t->atoms*(xs*t->barn)*linear(y.x,y.y,y.n,e);
        if(c<=0) continue;
        int k=lower(p->incident,p->n,e);
        double w=1;
        if(p->incident[k]!=e) {
            w=(e-p->incident[k-1])/(p->incident[k]-p->incident[k-1]);
            v[count++]=(Term){p->pdf[k-1], c*(1-w)};
        }
        v[count++]=(Term){p->pdf[k], c*w};
    }
    for(int i=0;i<count;i++) *end=fmax(*end,v[i].pdf.x[v[i].pdf.n-1]);
    return count;
}

/* Merge direct and back-mapped MT3 breakpoints, then intersect with each
   histogram. Reuse integrals only for identical, complete smooth pieces. */
static double density(const Tables *t, const Term *v, int n, double residual,
                      double a, double b, double lo, double hi, int covered) {
    double cuts[1026], cached[1026], sum=0;
    int m=0;
    cuts[m++]=lo;
    if(covered) {
        int i=lower(t->opt,t->no,lo), j=lower(t->opt,t->no,a);
        while(j<t->no && t->opt[j]<b) {
            double e=t->opt[j++];
            if(e<=a) continue;
            double mapped=energy(t,range(t,e)+residual);
            if(mapped<=lo || mapped>=hi) continue;
            while(i<t->no && t->opt[i]<mapped) {
                if(t->opt[i]>cuts[m-1]) cuts[m++]=t->opt[i];
                i++;
            }
            if(mapped>cuts[m-1]) cuts[m++]=mapped;
        }
        while(i<t->no && t->opt[i]<hi) {
            if(t->opt[i]>cuts[m-1]) cuts[m++]=t->opt[i];
            i++;
        }
    }
    cuts[m]=hi;
    for(int i=0;i<m;i++) cached[i]=-1;
    for(int k=0;k<n;k++) {
        Curve pdf=v[k].pdf;
        if(lo>=pdf.x[pdf.n-1] || hi<=pdf.x[0]) continue;
        int j=lower(pdf.x,pdf.n,lo);
        if(j>0 && pdf.x[j]>lo) j--;
        int idx=0;
        double mass=0;
        for(;j<pdf.n-1 && pdf.x[j]<hi;j++) {
            double y=pdf.y[j];
            if(y<=0) continue;
            double l=fmax(lo,pdf.x[j]), r=fmin(hi,pdf.x[j+1]);
            if(!covered) { mass+=y*(r-l); continue; }
            double part=0;
            while(l<r) {
                while(cuts[idx+1]<=l) idx++;
                double u=fmin(cuts[idx+1],r);
                if(cuts[idx]==l && u==cuts[idx+1]) {
                    if(cached[idx]<0) cached[idx]=survive(t,l,u,residual);
                    part+=cached[idx];
                } else part+=survive(t,l,u,residual);
                l=u;
            }
            mass+=y*part;
        }
        sum+=v[k].coeff*mass;
    }
    return sum;
}

/* Uniform depths recur at many incident energies. A cache entry describes
   one unweighted PDF only, at exactly the same residual Al and exit edges.
   Never share entries between calls or grids. */
typedef struct {
    Vec id;
    double rest, bin[512];
    int last, missing;
} Entry;
typedef struct { Entry entries[4]; int next; } Cache;

/* Eout cannot exceed the last nonzero birth support. Full bins only,
   including the legacy all-or-unity MT3 rule at the upper end. */
static int sample(const Tables *t, Vec edges, Vec ranges, int bins, double e0,
                  double r0, double d, double depth, double weight, double *out, Cache *cache) {
    double e=energy(t,r0-depth);
    if(!isfinite(e)) return -1;
    if(e>t->max_reaction) return 0;
    Term v[20];
    double end;
    int n=terms(t,e,v,&end);
    if(!n) return 0;
    double rest=d-depth, lo=energy(t,ranges[0]+rest);
    if(lo>=end) return 0;
    int valid=e0<=t->opt[t->no-1] || e0==e, missing=0;
    double prim=valid?exp(-fmax(0,optical(t,e0)-optical(t,e))):1;
    if(cache && n<=2) {
        Entry *hit[2];
        int last=0;
        /* More than one new entry in this sample must not evict the other. */
        for(int k=0;k<n;k++) {
            Entry *slot=NULL;
            for(int j=0;j<4;j++) {
                Entry *p=cache->entries+j;
                if(p->id==v[k].pdf.x && p->rest==rest) slot=p;
            }
            if(!slot) {
                do { slot=cache->entries+(cache->next++ % 4); } while(k && slot==hit[0]);
                slot->id=v[k].pdf.x; slot->rest=rest; slot->last=slot->missing=0;
                Term unit={v[k].pdf,1};
                double l=lo;
                for(int i=0;i<bins && l<unit.pdf.x[unit.pdf.n-1];i++) {
                    double h=energy(t,ranges[i+1]+rest);
                    int ok=h<=t->opt[t->no-1] && edges[i+1]<=t->opt[t->no-1];
                    double z=density(t,&unit,1,rest,edges[i],edges[i+1],l,h,ok);
                    if(!isfinite(z) || z<0) return -1;
                    slot->bin[i]=z;
                    if(z>0) { slot->last=i+1; slot->missing|=!ok; }
                    l=h;
                }
            }
            hit[k]=slot;
            if(slot->last>last) last=slot->last;
            if(v[k].coeff>0 && slot->last>0) missing|=!valid || slot->missing;
        }
        for(int i=0;i<last;i++) {
            double z=0;
            for(int k=0;k<n;k++) if(i<hit[k]->last) z+=v[k].coeff*hit[k]->bin[i];
            out[i]+=prim*z*weight;
        }
        return missing;
    }
    for(int i=0;i<bins && lo<end;i++) {
        double hi=energy(t,ranges[i+1]+rest);
        if(!isfinite(lo) || !isfinite(hi)) return -1;
        int covered=hi<=t->opt[t->no-1] && edges[i+1]<=t->opt[t->no-1];
        double z=density(t,v,n,rest,edges[i],edges[i+1],lo,hi,covered);
        if(!isfinite(z) || z<0) return -1;
        if(z>0) {
            missing|=(!valid || !covered);
            out[i]+=prim*z*weight;
        }
        lo=hi;
    }
    return missing;
}

/* Each worker writes only its own rows. The last column is the coverage flag. */
EXPORT int responses(Vec packed, double d, Vec edges, int bins, int halves,
                     Vec inputs, int count, double *result) {
    Tables t;
    unpack(&t,packed);
    if(bins<1 || bins>512 || (halves!=1 && halves!=2)) return 1;
    double ranges[513];
    for(int i=0;i<=bins;i++) {
        ranges[i]=range(&t,edges[i]);
        if(!isfinite(ranges[i]) || ranges[i]+d>t.range[t.nr-1]) return 2;
    }
    Cache *cache=calloc(96*halves,sizeof(Cache));
    if(!cache) return 6;
    int error=0;
    for(int i=0;i<count;i++) {
        double e=inputs[i], r=range(&t,e), active=fmin(d,r-t.range[0]);
        if(!isfinite(r)) {error=3; break;}
        double *out=result+i*(bins+1);
        for(int j=0;j<=bins;j++) out[j]=0;
        if(active<=0) continue;
        int index=lower(t.depths,t.nd,r)-1;
        int missing=0;
        double l=0;
        for(int b=1;b<=24;b++) {
            double stop=active*b/24;
            while(l<stop) {
                while(index>=0 && r-t.depths[index]<=l) index--;
                /* The Python partition tests *strictly* against active before
                   combining with the rounded endpoint active*24/24. */
                double u=index>=0 && r-t.depths[index]<active?fmin(stop,r-t.depths[index]):stop;
                double center=l+(u-l)/2;
                for(int h=0;h<halves;h++) {
                    double left=h==0?l:center, right=h==halves-1?u:center;
                    if(left>=right) {error=4; goto done;}
                    double mid=0.5*(left+right), half=0.5*(right-left);
                    for(int j=0;j<4;j++) {
                        int flag=sample(&t,edges,ranges,bins,e,r,d,
                                        mid+half*t.z[j],half*t.w[j],out,
                                        active==d && u==stop && l==d*(b-1)/24 ?
                                        cache+((b-1)*halves+h)*4+j : NULL);
                        if(flag<0) {error=5; goto done;}
                        missing|=flag;
                    }
                }
                l=u;
            }
        }
        out[bins]=missing;
    }
done:
    free(cache);
    return error;
}
