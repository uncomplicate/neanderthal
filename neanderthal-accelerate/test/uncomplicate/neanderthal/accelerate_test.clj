 ;;   Copyright (c) Dragan Djuric. All rights reserved.
;;   The use and distribution terms for this software are covered by the
;;   Eclipse Public License 1.0 (http://opensource.org/licenses/eclipse-1.0.php) or later
;;   which can be found in the file LICENSE at the root of this distribution.
;;   By using this software in any fashion, you are agreeing to be bound by
;;   the terms of this license.
;;   You must not remove this notice, or any other, from this software.

(ns ^{:author "Dragan Djuric"}
    uncomplicate.neanderthal.accelerate-test
  (:require [midje.sweet :refer [facts throws =>]]
            [uncomplicate.neanderthal
             [core :refer [ge tr sy gb tr tb sb sp tp gt dt st gd vctr row submatrix copy! transfer!]]
             [vect-math :refer [div div!]]
             [native :refer [factory-by-type]]
             [block-test :as block-test]
             [real-test :as real-test]
             [integer-test :as integer-test]
             [math-test :as math-test]
             [random-test :as random-test]
             #_[sparse-test :as sparse-test]];;TODO dependent on MKL constants!
            [uncomplicate.neanderthal.internal.cpp.accelerate.factory
             :refer [accelerate-float accelerate-double accelerate-half
                     accelerate-int accelerate-long accelerate-short accelerate-byte]]))
(facts "factory-by-type test"
       (factory-by-type :float) => accelerate-float
       (factory-by-type :double) => accelerate-double
       (factory-by-type :half) => accelerate-half
       (factory-by-type :int) => accelerate-int
       (factory-by-type :long) => accelerate-long
       (factory-by-type :short) => accelerate-short
       (factory-by-type :byte) => accelerate-byte)

(block-test/test-all accelerate-double)
(block-test/test-all accelerate-float)
(block-test/test-host accelerate-float)
(block-test/test-host accelerate-double)

(for [factory0 [accelerate-double accelerate-float]
      factory1 [accelerate-long accelerate-int accelerate-short accelerate-byte accelerate-half]]
  [(block-test/test-two-factories factory0 factory1)
   (block-test/test-two-factories factory1 factory0)]) ;;TODO

(for [factory0 [accelerate-double accelerate-float accelerate-half]
      factory1 [accelerate-double accelerate-float]]
  [(block-test/test-two-factories factory0 factory1)
   (block-test/test-two-factories factory1 factory0)])

(block-test/test-extend-buffer accelerate-float)
(real-test/test-diag-equal accelerate-double)
(real-test/test-diag-equal accelerate-float)

(real-test/test-blas accelerate-double)
(real-test/test-blas accelerate-float)
(real-test/test-blas-host accelerate-double)
(real-test/test-blas-host accelerate-float)
(integer-test/test-basic-integer accelerate-long)
(integer-test/test-basic-integer accelerate-int)
(integer-test/test-basic-integer accelerate-short)
(integer-test/test-basic-integer accelerate-byte)
(integer-test/test-basic-integer-host accelerate-long)
(integer-test/test-basic-integer-host accelerate-int)
(integer-test/test-basic-integer-host accelerate-short)
(integer-test/test-basic-integer-host accelerate-byte)

(real-test/test-blas-sy-host accelerate-double)
(real-test/test-blas-sy-host accelerate-float)

(real-test/test-blas-gb accelerate-double)
(real-test/test-blas-gb accelerate-float)
(real-test/test-blas-gb-host accelerate-double)
(real-test/test-blas-gb-host accelerate-float)

(real-test/test-blas-sb accelerate-double)
(real-test/test-blas-sb accelerate-float)
(real-test/test-blas-sb-host accelerate-double)
(real-test/test-blas-sb-host accelerate-float)

(real-test/test-blas-tb accelerate-double)
(real-test/test-blas-tb accelerate-float)
(real-test/test-blas-tb-host accelerate-double)
(real-test/test-blas-tb-host accelerate-float)

(real-test/test-blas-tp accelerate-double)
(real-test/test-blas-tp accelerate-float)
(real-test/test-blas-tp-host accelerate-double)
(real-test/test-blas-tp-host accelerate-float)

(real-test/test-blas-sp accelerate-double)
(real-test/test-blas-sp accelerate-float)
(real-test/test-blas-sp-host accelerate-double)
(real-test/test-blas-sp-host accelerate-float)

(real-test/test-blas-gd accelerate-double)
(real-test/test-blas-gd accelerate-float)
(real-test/test-blas-gd-host accelerate-double)
(real-test/test-blas-gd-host accelerate-float)

(real-test/test-blas-gt accelerate-double)
(real-test/test-blas-gt accelerate-float)
(real-test/test-blas-gt-host accelerate-double)
(real-test/test-blas-gt-host accelerate-float)

(real-test/test-blas-dt accelerate-double)
(real-test/test-blas-dt accelerate-float)
(real-test/test-blas-dt-host accelerate-double)
(real-test/test-blas-dt-host accelerate-float)

(real-test/test-blas-st accelerate-double)
(real-test/test-blas-st accelerate-float)
(real-test/test-blas-st-host accelerate-double)
(real-test/test-blas-st-host accelerate-float)


(math-test/test-all-host accelerate-double)
(math-test/test-all-host accelerate-float)

;; Division must be correctly rounded (IEEE 754), also with strides, offsets, and mixed layouts.
(defn test-exact-div [factory ->real ->array]
  (let [m 7
        n 300
        rnd (java.util.Random. 42)
        as (vec (repeatedly (* m n) #(->real (- (.nextInt rnd 10000000) 3000000))))
        bs (vec (repeatedly (* m n) #(->real (inc (.nextInt rnd 1000)))))
        quotient (fn [x y] (->real (/ (double x) (double y))))
        expected (mapv quotient as bs)
        entries (fn [x] (vec (transfer! x (->array (* m n)))))
        ;; The entries in column-major order, whatever the layout of the matrix.
        ge-entries (fn [x] (entries (copy! x (ge factory m n))))
        ge-of (fn [source layout] (copy! (ge factory m n source) (ge factory m n {:layout layout})))
        sub-of (fn [source layout]
                 (copy! (ge factory m n source)
                        (submatrix (ge factory (+ 2 m) (+ 3 n) {:layout layout}) 1 2 m n)))]
    (facts "The smallest example."
           (vec (transfer! (div (vctr factory [-300 5 0]) (vctr factory [100 0 7])) (->array 3)))
           => [-3.0 ##Inf 0.0])
    (facts "Contiguous vectors."
           (= expected (entries (div (vctr factory as) (vctr factory bs)))) => true)
    (facts "In place, for both operands."
           (let [a (vctr factory as)] (= expected (entries (div! a (vctr factory bs) a)))) => true
           (let [b (vctr factory bs)] (= expected (entries (div! (vctr factory as) b b)))) => true)
    (facts "Vectors with strides."
           (let [a (ge-of as :column)
                 b (ge-of bs :column)
                 y (ge factory m n)]
             (dotimes [i m]
               (div! (row a i) (row b i) (row y i)))
             (= expected (ge-entries y)) => true))
    (facts "Vectors: all combinations of strided and contiguous."
           (let [a (ge-of as :column)
                 b (ge-of bs :column)
                 expected-row (fn [i] (mapv #(nth expected (+ (long i) (* m (long %)))) (range n)))
                 row-entries (fn [x] (vec (transfer! x (->array n))))
                 strided (fn [x i] (row x i))
                 contiguous (fn [x i] (copy! (row x i) (vctr factory n)))]
             (doseq [of-a [strided contiguous]
                     of-b [strided contiguous]
                     of-y [strided contiguous]
                     i [0 3 6]]
               (= (expected-row i)
                  (row-entries (div! (of-a a i) (of-b b i) (of-y (ge factory m n) i)))) => true)))
    (facts "Matrices: all combinations of layouts, whole and with gaps."
           (doseq [a [(ge-of as :column) (ge-of as :row)]
                   b [(ge-of bs :column) (ge-of bs :row)]
                   layout [:column :row]]
             (= expected (ge-entries (div! a b (ge factory m n {:layout layout})))) => true)
           (doseq [layout [:column :row]]
             (= expected (ge-entries (div! (sub-of as layout) (sub-of bs layout)
                                           (sub-of (repeat (* m n) 0) layout)))) => true)
           (let [zeros (repeat (* m n) 0)]
             (doseq [of-a [ge-of sub-of]
                     of-b [ge-of sub-of]
                     of-y [ge-of sub-of]
                     layout-a [:column :row]
                     layout-b [:column :row]
                     layout-y [:column :row]]
               (= expected (ge-entries (div! (of-a as layout-a) (of-b bs layout-b)
                                             (of-y zeros layout-y)))) => true)))
    (facts "Triangular and symmetric matrices."
           (let [k 50
                 sq-as (take (* k k) as)
                 sq-bs (take (* k k) bs)]
             (doseq [uplo [:lower :upper]
                     layout-a [:column :row]
                     layout-b [:column :row]
                     layout-y [:column :row]
                     [constructor options] [[tr {}] [sy {}]]]
               (let [a (constructor factory k sq-as (assoc options :layout layout-a :uplo uplo))
                     b (constructor factory k sq-bs (assoc options :layout layout-b :uplo uplo))
                     y (div! a b (constructor factory k (assoc options :layout layout-y :uplo uplo)))]
                 (every? true? (for [i (range k) j (range k)
                                     :when (if (= :lower uplo) (<= (long j) (long i)) (<= (long i) (long j)))]
                                 (= (quotient (a i j) (b i j)) (->real (y i j)))))
                 => true))))))

(test-exact-div accelerate-double double double-array)
(test-exact-div accelerate-float float float-array)

(random-test/test-all accelerate-double)
(random-test/test-all accelerate-float)
(random-test/test-all-host accelerate-double)
(random-test/test-all-host accelerate-float)

;; (sparse-test/test-all accelerate-float accelerate-double)
;; (sparse-test/test-all accelerate-double accelerate-float)

(real-test/test-lapack accelerate-double)
(real-test/test-lapack accelerate-float)
