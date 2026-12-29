use nalgebra::{Matrix3, SMatrix, SVector};

use crate::{Control, EngineError, Result, RgbImage, Stage};
use super::{operator::MeasurementOperator, wp13};

pub struct Solution {
    pub image: RgbImage,
    pub transforms: Vec<[[f64; 3]; 3]>,
    pub first_iterations: usize,
    pub iterations: usize,
}

fn matrix(values: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|r,c| values[r][c])
}

fn array(m: Matrix3<f64>) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| m[(r,c)]))
}

fn corner_shift(a: &Matrix3<f64>, b: &Matrix3<f64>, size: (usize,usize)) -> f64 {
    [(0.0,0.0), ((size.0-1) as f64,0.0), (0.0,(size.1-1) as f64), ((size.0-1) as f64,(size.1-1) as f64)]
        .into_iter().map(|(x,y)| {
            let p = a * nalgebra::Vector3::new(x,y,1.0);
            let q = b * nalgebra::Vector3::new(x,y,1.0);
            (p[0]/p[2]-q[0]/q[2]).hypot(p[1]/p[2]-q[1]/q[2])
        }).fold(0.0, f64::max)
}

pub(crate) fn derivatives(image: &RgbImage, ratio: f64) -> (RgbImage, RgbImage) {
    let (w,h)=(image.width,image.height);
    let mut gx=vec![[0.0;3];w*h];
    let mut gy=gx.clone();
    let c=(ratio/12.0) as f32;
    for y in 0..h { for x in 0..w { for k in 0..3 {
        let p=|xx:isize,yy:isize| image.pixels[yy.clamp(0,h as isize-1) as usize*w+xx.clamp(0,w as isize-1) as usize][k];
        let (xx,yy)=(x as isize,y as isize);
        gx[y*w+x][k]=c*(8.0*(p(xx+1,yy)-p(xx-1,yy))-(p(xx+2,yy)-p(xx-2,yy)));
        gy[y*w+x][k]=c*(8.0*(p(xx,yy+1)-p(xx,yy-1))-(p(xx,yy+2)-p(xx,yy-2)));
    }}}
    (RgbImage{width:w,height:h,pixels:gx}, RgbImage{width:w,height:h,pixels:gy})
}

pub(crate) struct Fit<'a> {
    pub input: &'a wp13::Inputs<'a>,
    pub camera: &'a RgbImage,
    pub gx: &'a RgbImage,
    pub gy: &'a RgbImage,
    pub noise: (f64,f64,f64),
}

pub(crate) struct FitOptions {
    pub iterations: usize,
    pub tolerance: f64,
    pub fixed_sigma: Option<f32>,
}

impl Fit<'_> {
    pub(crate) fn sampler(&self, transform: Matrix3<f64>) -> Result<MeasurementOperator> {
        MeasurementOperator::new(self.input.lr_size, (self.camera.width,self.camera.height),
            self.input.ratio, self.input.pattern, &[array(transform)], self.input.lens_sigma, self.input.colour)
    }

    pub(crate) fn fit(&self, index: usize, original: Matrix3<f64>, options: FitOptions, control: &Control) -> Result<(Matrix3<f64>,f64,f64)> {
        let (w,h)=self.input.lr_size;
        let (cx,cy,s)=((w-1) as f64/2.0,(h-1) as f64/2.0,w.max(h) as f64/2.0);
        let norm=Matrix3::new(1.0/s,0.0,-cx/s,0.0,1.0/s,-cy/s,0.0,0.0,1.0);
        let denorm=norm.try_inverse().ok_or_else(|| EngineError::Invalid("invalid refinement geometry".into()))?;
        let mut wmat=original/original[(2,2)];
        let mut gain=1.0f64;
        let mut offset=0.0f64;
        let mut best=(f64::INFINITY,wmat,gain,offset);
        let mut total=[0.0f64;8];
        let prior=[(s/0.5).powi(2),(s/0.5).powi(2),(s/0.5).powi(2),(s/0.5).powi(2),
            (s/0.5).powi(2),(s/0.5).powi(2),(s/0.25).powi(2),(s/0.25).powi(2),400.0,10000.0];
        let initial_prediction=self.sampler(wmat)?.sample_camera(self.camera)?.remove(0);
        let sigmas: Vec<f32>=initial_prediction.iter().map(|&pred| {
            options.fixed_sigma.unwrap_or_else(|| {
                ((self.noise.0 as f32+self.noise.1 as f32*pred.clamp(0.0,1.0))
                    .max((0.5*self.noise.2).powi(2) as f32)).sqrt()
            })
        }).collect();
        for it in 0..=options.iterations {
            control.check()?;
            let op=self.sampler(wmat)?;
            let pred=op.sample_camera(self.camera)?.remove(0);
            let valid=op.valid_masks().remove(0);
            let count=valid.iter().filter(|v| **v).count();
            if count<256 { break; }
            let mut cost=0.0f32;
            let mut residual=vec![0.0f32;pred.len()];
            for i in 0..pred.len() {
                if valid[i] {
                    residual[i]=(gain as f32*pred[i]+offset as f32-self.input.mosaics[index][i])/sigmas[i];
                    cost+=(1.0+residual[i]*residual[i]/9.0).ln();
                }
            }
            let cost=cost as f64*4.5/count as f64;
            if cost<best.0 { best=(cost,wmat,gain,offset); }
            else if it>0 && cost>best.0*(1.0+1e-6) { break; }
            if it==options.iterations { break; }
            let dx=op.sample_camera(self.gx)?.remove(0);
            let dy=op.sample_camera(self.gy)?.remove(0);
            let inverse=wmat.try_inverse().ok_or_else(|| EngineError::Invalid("singular refinement pose".into()))?;
            let mut lhs=[[0.0f32;10];10];
            let mut rhs=[0.0f32;10];
            for i in 0..pred.len() {
                if !valid[i] { continue; }
                let (x,y)=((i%w) as f64,(i/w) as f64);
                let p=inverse*nalgebra::Vector3::new(x,y,1.0);
                let u=((p[0]/p[2]-cx)/s) as f32;
                let v=((p[1]/p[2]-cy)/s) as f32;
                let ax=dx[i]*(gain*s) as f32/sigmas[i];
                let ay=dy[i]*(gain*s) as f32/sigmas[i];
                let q=ax*u+ay*v;
                let j=[ax*u,ax*v,ax,ay*u,ay*v,ay,-q*u,-q*v,pred[i]/sigmas[i],1.0/sigmas[i]];
                let wt=1.0/(1.0+residual[i]*residual[i]/9.0);
                for a in 0..10 {
                    rhs[a]+=j[a]*wt*residual[i];
                    for b in 0..10 { lhs[a][b]+=j[a]*wt*j[b]; }
                }
            }
            let mut hessian=SMatrix::<f64,10,10>::from_fn(|a,b| lhs[a][b] as f64);
            let mut gradient=SVector::<f64,10>::from_fn(|a,_| rhs[a] as f64);
            for i in 0..10 { hessian[(i,i)]+=prior[i]; }
            for i in 0..8 { gradient[i]+=prior[i]*total[i]; }
            gradient[8]+=prior[8]*(gain-1.0);
            gradient[9]+=prior[9]*offset;
            let Some(delta)=hessian.lu().solve(&-gradient) else { break; };
            let d=Matrix3::new(1.0+delta[0],delta[1],delta[2],delta[3],1.0+delta[4],delta[5],delta[6],delta[7],1.0);
            let Some(inv_delta)=(denorm*d*norm).try_inverse() else { break; };
            let mut next=wmat*inv_delta;
            next/=next[(2,2)];
            let step=corner_shift(&wmat,&next,(w,h));
            if !step.is_finite() || step>3.0 { break; }
            wmat=next; gain+=delta[8]; offset+=delta[9];
            for i in 0..8 { total[i]+=delta[i]; }
            if step<options.tolerance {
                let op=self.sampler(wmat)?;
                let p=op.sample_camera(self.camera)?.remove(0);
                let valid=op.valid_masks().remove(0);
                let mut cost=0.0f32;
                let count=valid.iter().filter(|v| **v).count();
                for i in 0..p.len() { if valid[i] {
                    let r=(gain as f32*p[i]+offset as f32-self.input.mosaics[index][i])/sigmas[i];
                    cost+=(1.0+r*r/9.0).ln();
                }}
                let cost=cost as f64*4.5/count.max(1) as f64;
                if cost<best.0 { best=(cost,wmat,gain,offset); }
                break;
            }
        }
        Ok((best.1,best.2,best.3))
    }
}

pub fn solve(input: &wp13::Inputs<'_>, options: &wp13::Options, first_iterations: usize, control: &Control) -> Result<Solution> {
    let first_options=wp13::Options { iterations:first_iterations.min(options.iterations), blind_weight:0.2, ..*options };
    let first=wp13::solve(input,&first_options,&control.range(0.0,0.2))?;
    control.report(Stage::Refine,0.25)?;
    let op=MeasurementOperator::new(input.lr_size,(input.initial.width,input.initial.height),input.ratio,input.pattern,
        input.transforms,input.lens_sigma,input.colour)?.matched_psf(input.lens_sigma)?;
    let camera=op.camera_field(&first.image)?;
    let (gx,gy)=derivatives(&camera,input.ratio);
    let noise=match input.noise { Some(n)=>n,None=>wp13::estimate_noise(&input.mosaics[input.reference],input.lr_size,input.pattern)? };
    let fitter=Fit { input,camera:&camera,gx:&gx,gy:&gy,noise };
    let fits=input.transforms.iter().enumerate().map(|(i,&m)| {
        fitter.fit(i,matrix(m),FitOptions { iterations: 8, tolerance: 5e-4, fixed_sigma: None },control)
    }).collect::<Result<Vec<_>>>()?;
    let reference=&fits[input.reference];
    let inverse=reference.0.try_inverse().ok_or_else(|| EngineError::Invalid("singular reference pose".into()))?;
    let mut transforms=Vec::with_capacity(fits.len());
    let mut mosaics=input.mosaics.to_vec();
    for (i,(w,g,o)) in fits.iter().enumerate() {
        let mut pose=*w*inverse; pose/=pose[(2,2)];
        if i==input.reference { pose=Matrix3::identity(); }
        else {
            let gain=g/reference.1;
            let offset=o-gain*reference.2;
            if !gain.is_finite() || gain.abs()<1e-12 { return Err(EngineError::Invalid("invalid photometric refinement".into())); }
            for v in &mut mosaics[i] { *v=(*v-offset as f32)/gain as f32; }
        }
        transforms.push(array(pose));
    }
    let middle_input=wp13::Inputs { initial:&first.image,start:None,mosaics:&mosaics,transforms:&transforms,noise:Some(noise),..*input };
    let middle_options=wp13::Options { iterations:30, blind_weight:0.2, ..*options };
    let middle=wp13::solve(&middle_input,&middle_options,&control.range(0.3,0.7))?;
    let final_input=wp13::Inputs { initial:input.initial,start:Some(&middle.image),mosaics:&mosaics,transforms:&transforms,noise:Some(noise),..*input };
    let final_options=wp13::Options { blind_weight:0.2, ..*options };
    let final_result=wp13::solve(&final_input,&final_options,&control.range(0.7,1.0))?;
    Ok(Solution { image:final_result.image,transforms,first_iterations:first.iterations,iterations:final_result.iterations })
}
