#include <sycl/sycl.hpp>

#include <iostream>

int main()
{
    int value = 41;
    sycl::queue queue;
    {
        sycl::buffer<int, 1> buffer(&value, sycl::range<1>(1));
        queue.submit([&](sycl::handler& handler) {
            auto data = buffer.get_access<sycl::access::mode::read_write>(handler);
            handler.single_task([=] { data[0] += 1; });
        }).wait_and_throw();
    }

    if (value != 42) {
        std::cerr << "SYCL JIT check expected 42 and got " << value << '\n';
        return 1;
    }
    std::cout << "SYCL JIT check passed on "
              << queue.get_device().get_info<sycl::info::device::name>() << '\n';
}
