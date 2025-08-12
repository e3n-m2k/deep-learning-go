```sh
go run main.gi
```

```sh
gnuplot -e "set dgrid3d 30,30; set hidden3d; splot 'loss_landscape.txt' using 1:2:3 with lines palette; pause -1"
```