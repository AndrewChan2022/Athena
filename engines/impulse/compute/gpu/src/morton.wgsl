fn spread(v: u32) -> u32 {
    var x = (v | (v<<16u)) & 0x030000ffu;
    x = (x | (x<<8u)) & 0x0300f00fu;
    x = (x | (x<<4u)) & 0x030c30c3u;
    return (x | (x<<2u)) & 0x09249249u;
}

fn morton_key(q: vec3u) -> u32 {
    return spread(q.x) | (spread(q.y)<<1u) | (spread(q.z)<<2u);
}
