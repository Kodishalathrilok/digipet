#[path = "../src/sprite.rs"] mod sprite;
fn main(){
    let s = sprite::Sprite::build(false);
    for (x,y) in [(140,10),(70,30),(70,60),(40,100),(88,88),(87,128)] {
        let a = s.alpha[(y*s.w+x) as usize];
        println!("local({x:3},{y:3}) alpha={a:3}  my_threshold(>=128)={:5}  windows_rule(>0)={}",
            a>=128, a>0);
    }
}
