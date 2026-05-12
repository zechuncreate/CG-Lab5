import taichi as ti
ti.init(arch=ti.cpu)

res_x, res_y = 800, 600
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(res_x, res_y))

# 全局参数字段
light_x = ti.field(ti.f32, shape=())
light_y = ti.field(ti.f32, shape=())
light_z = ti.field(ti.f32, shape=())
max_bounce = ti.field(ti.i32, shape=())

# 材质常量
MAT_DIFFUSE = 0
MAT_MIRROR = 1

@ti.func
def normalize(v):
    return v / v.norm(1e-6)

@ti.func
def reflect(I, N):
    return I - 2.0 * I.dot(N) * N

@ti.func
def intersect_sphere(ro, rd, center, radius):
    t = -1.0
    normal = ti.Vector([0.0, 0.0, 0.0])
    oc = ro - center
    b = 2.0 * oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    delta = b * b - 4.0 * c
    if delta > 0:
        t1 = (-b - ti.sqrt(delta)) / 2.0
        if t1 > 0:
            t = t1
            p = ro + rd * t
            normal = normalize(p - center)
    return t, normal

@ti.func
def intersect_plane(ro, rd, plane_y):
    t = -1.0
    normal = ti.Vector([0.0, 1.0, 0.0])
    if ti.abs(rd.y) > 1e-6:
        t1 = (plane_y - ro.y) / rd.y
        if t1 > 0:
            t = t1
    return t, normal

@ti.func
def scene_intersect(ro, rd):
    min_t = 1e10
    hit_n = ti.Vector([0.0, 0.0, 0.0])
    hit_c = ti.Vector([0.0, 0.0, 0.0])
    hit_mat = MAT_DIFFUSE

    # 红球
    t, n = intersect_sphere(ro, rd, ti.Vector([-1.5, 0.0, 0.0]), 1.0)
    if 0 < t < min_t:
        min_t = t
        hit_n = n
        hit_c = ti.Vector([0.8, 0.1, 0.1])
        hit_mat = MAT_DIFFUSE

    # 镜面球
    t, n = intersect_sphere(ro, rd, ti.Vector([1.5, 0.0, 0.0]), 1.0)
    if 0 < t < min_t:
        min_t = t
        hit_n = n
        hit_c = ti.Vector([0.9, 0.9, 0.9])
        hit_mat = MAT_MIRROR

    # 棋盘格地面
    t, n = intersect_plane(ro, rd, -1.0)
    if 0 < t < min_t:
        min_t = t
        hit_n = n
        hit_mat = MAT_DIFFUSE
        p = ro + rd * t
        scale = 2.0
        if (ti.floor(p.x * scale) + ti.floor(p.z * scale)) % 2 == 0:
            hit_c = ti.Vector([0.2, 0.2, 0.2])
        else:
            hit_c = ti.Vector([0.8, 0.8, 0.8])

    return min_t, hit_n, hit_c, hit_mat

@ti.kernel
def render():
    light_pos = ti.Vector([light_x[None], light_y[None], light_z[None]])
    bg_color = ti.Vector([0.05, 0.15, 0.2])

    for i, j in pixels:
        u = (i - res_x / 2.0) / res_y * 2.0
        v = (j - res_y / 2.0) / res_y * 2.0

        ro = ti.Vector([0.0, 1.0, 5.0])
        rd = normalize(ti.Vector([u, v - 0.2, -1.0]))

        final_color = ti.Vector([0.0, 0.0, 0.0])
        throughput = ti.Vector([1.0, 1.0, 1.0])

        for _ in range(max_bounce[None]):
            t, N, obj_color, mat = scene_intersect(ro, rd)
            if t > 1e9:
                final_color += throughput * bg_color
                break

            p = ro + rd * t
            if mat == MAT_MIRROR:
                ro = p + N * 1e-4
                rd = normalize(reflect(rd, N))
                throughput *= 0.8 * obj_color
            else:
                L = normalize(light_pos - p)
                shadow_origin = p + N * 1e-4
                shadow_t, _, _, _ = scene_intersect(shadow_origin, L)
                dist_L = (light_pos - p).norm()

                in_shadow = shadow_t < dist_L
                ambient = 0.2 * obj_color
                diffuse = ti.Vector([0.0, 0.0, 0.0])
                if not in_shadow:
                    diff = ti.max(0.0, N.dot(L))
                    diffuse = 0.8 * diff * obj_color
                final_color += throughput * (ambient + diffuse)
                break
        pixels[i, j] = ti.math.clamp(final_color, 0.0, 1.0)

def main():
    # 初始值
    light_x[None] = 2.0
    light_y[None] = 4.0
    light_z[None] = 3.0
    max_bounce[None] = 3

    window = ti.ui.Window("光线追踪实验", (res_x, res_y))
    canvas = window.get_canvas()
    gui = window.get_gui()

    while window.running:
        # ========== 关键：滑块实时赋值回字段，保证能动 ==========
        with gui.sub_window("控制面板", 0.72, 0.02, 0.25, 0.28):
            light_x[None] = gui.slider_float("Light X", light_x[None], -5.0, 5.0)
            light_y[None] = gui.slider_float("Light Y", light_y[None], 1.0, 8.0)
            light_z[None] = gui.slider_float("Light Z", light_z[None], -5.0, 5.0)
            max_bounce[None] = gui.slider_int("Max Bounces", max_bounce[None], 1, 5)

        render()
        canvas.set_image(pixels)
        window.show()

if __name__ == "__main__":
    main()