#!/usr/bin/env python3
import tensorflow as tf
import numpy as np
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, default="", help="The model checkpoint")
parser.add_argument("--output", type=str, default="", help="The output numpy file")

def main():
    FLAGS = parser.parse_args()

    if FLAGS.input == '':
        print('You must specify --input value (--output is optional)')
        return

    # check input exists
    if not os.path.exists(FLAGS.input + '.meta'):
        print('Input %s.meta does not exist' % FLAGS.input)
        return

    # Disable eager execution for graph-mode compatibility
    tf.compat.v1.disable_eager_execution()

    # load metagraph and its weights
    meta = tf.compat.v1.train.import_meta_graph(FLAGS.input + '.meta',
        clear_devices=True)
    var_list = tf.compat.v1.get_collection('trainable_variables')

    # extract variable values
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    with tf.compat.v1.Session() as sess:
        meta.restore(sess, FLAGS.input)
        val_list = sess.run(var_list)

    # store variable in dict
    data = dict()
    for i in range(len(var_list)):
        var = var_list[i]
        val = val_list[i]
        data[var.name] = val

    # save whole data to file
    fname = FLAGS.output
    if fname == '':
        fname = 'output.npy'
    elif not fname.endswith('.npy'):
        fname += '.npy'
    np.save(fname, data)
    print('Saved %s' % fname)

if __name__ == '__main__':
    main()
