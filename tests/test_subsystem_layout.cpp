#include "subsystem_layout.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>
#include <limits>


void require(bool condition)
{
    if (!condition) {

        throw std::runtime_error(
            "Subsystem layout test failed"
        );
    }
}


int main()
{
    // Test 1: Three subsystems

    const SubsystemLayout layout({
        {"ion", 2},
        {"electron", 3},
        {"photon", 4}
    });

    require(layout.size() == 24);

    require(layout.num_subsystems() == 3);

    require(layout.axis("ion") == 0);
    require(layout.axis("electron") == 1);
    require(layout.axis("photon") == 2);

    require(layout.dimension("ion") == 2);
    require(layout.dimension("electron") == 3);
    require(layout.dimension("photon") == 4);

    std::cout
        << "Subsystem dimensions: PASSED\n";


    // Test 2: Tensor indexing

    require(layout.index({0, 0, 0}) == 0);

    require(layout.index({0, 1, 2}) == 6);

    require(layout.index({1, 1, 2}) == 18);

    require(layout.index({1, 2, 3}) == 23);

    std::cout
        << "Tensor indexing: PASSED\n";


    // Test 3: Inverse indexing

    require(
        layout.coordinates(18)
        == std::vector<std::size_t>{1, 1, 2}
    );

    for (std::size_t n = 0;
         n < layout.size(); ++n) {

        require(
            layout.index(layout.coordinates(n))
            == n
        );
    }

    std::cout
        << "Inverse tensor indexing: PASSED\n";


    // Test 4: Arbitrary number of subsystems

    const SubsystemLayout larger({
        {"A", 2},
        {"B", 3},
        {"C", 4},
        {"D", 5}
    });

    require(larger.size() == 120);

    for (std::size_t n = 0;
         n < larger.size(); ++n) {

        require(
            larger.index(larger.coordinates(n))
            == n
        );
    }

    std::cout
        << "Arbitrary subsystem count: PASSED\n";


    // Test 5: Reject duplicate names

    bool rejected = false;

    try {

        const SubsystemLayout invalid({
            {"electron", 3},
            {"electron", 4}
        });
    }
    catch (const std::invalid_argument&) {

        rejected = true;
    }

    require(rejected);


    // Test 6: Reject zero dimensions

    rejected = false;

    try {

        const SubsystemLayout invalid({
            {"ion", 0}
        });
    }
    catch (const std::invalid_argument&) {

        rejected = true;
    }

    require(rejected);


    // Test 7: Reject out-of-range indices

    rejected = false;

    try {

        layout.index({2, 0, 0});
    }
    catch (const std::out_of_range&) {

        rejected = true;
    }

    require(rejected);


    // Test 8: Reject dimension overflow

    rejected = false;

    try {

        const SubsystemLayout invalid({
            {"A",
             std::numeric_limits<std::size_t>::max()},
            {"B", 2}
        });
    }
    catch (const std::overflow_error&) {

        rejected = true;
    }

    require(rejected);

    std::cout
        << "Subsystem layout validation: PASSED\n";


    std::cout
        << "\nAll subsystem layout tests PASSED\n";

    return 0;
}